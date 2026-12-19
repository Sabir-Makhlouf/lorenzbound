"""Stage B: High-throughput Materials Project VASP+BoltzTraP validation script.

Requires the environment variable MP_API_KEY to be set before execution:
    export MP_API_KEY="YOUR_MATERIALS_PROJECT_API_KEY"
    python scripts/run_mp_dft_validation.py --max-crystals 5000 --out-dir results_stage_b
"""

import os
import re
import sys
import math
import json
import time
import argparse
import requests
import numpy as np
import pandas as pd
from lorenzbound import KB_OVER_E_V, L_UNIT_SI, kim_snyder_lorenz, audit_transport_dataframe

SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
SI_PREFIX = {
    "Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12,
    "G": 1e9,  "M": 1e6,  "k": 1e3,  "h": 1e2,  "da": 1e1, "": 1.0,
    "d": 1e-1, "c": 1e-2, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
    "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18,
}


def decode_mp_b26(mpid: str) -> str:
    if not isinstance(mpid, str) or "-" not in mpid:
        return str(mpid)
    pref, rest = mpid.split("-", 1)
    if rest.isdigit():
        return mpid
    if rest.isalpha() and rest.islower():
        val = 0
        for ch in rest:
            val = val * 26 + (ord(ch) - ord("a"))
        return f"{pref}-{val}"
    return mpid


def normalize_unit_str(unit_str: str) -> str:
    if not unit_str:
        return ""
    u = str(unit_str).strip()
    u = re.sub(r"[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m.group(0).translate(SUP_MAP), u)
    return u.replace("\u2126", "Ω").replace("μ", "µ").replace("·", "*").replace("×", "*").replace("**", "^")


def parse_unit_scale(unit_str: str, qtype: str):
    u = normalize_unit_str(unit_str)
    if not u:
        return 1.0, False
    pref = 1.0
    m_pref = re.match(r"^\s*(?:(?:1\s*\*\s*)?10\^([+-]?\d+)|1e([+-]?\d+))\s*\*?\s*", u, flags=re.IGNORECASE)
    if m_pref:
        exp_val = int(m_pref.group(1) if m_pref.group(1) is not None else m_pref.group(2))
        pref *= 10.0 ** exp_val
        u = u[m_pref.end():]
    raw_tokens = re.findall(r"\(|\)|/|\*|[^\s\(\)/\*\^]+(?:\^[+-]?\d+)?", u)
    scale, has_K2, in_den = pref, False, False
    P_RE = r"(da|Y|Z|E|P|T|G|M|k|h|d|c|m|u|µ|n|p|f|a|)"
    for tok in raw_tokens:
        if tok == "/":
            in_den = True
            continue
        if tok in ("*", "(", ")"):
            continue
        base, exp_s = tok.split("^", 1) if "^" in tok else (tok, "1")
        try:
            pwr = (-1 if in_den else 1) * int(exp_s)
        except ValueError:
            pwr = -1 if in_den else 1
        if base in ("1", "1.0"):
            continue
        if base == "K":
            if abs(pwr) >= 2:
                has_K2 = True
            continue
        m_s = re.fullmatch(P_RE + r"s", base)
        if m_s and base != "S":
            scale *= SI_PREFIX[m_s.group(1)] ** pwr
            continue
        m_m = re.fullmatch(P_RE + r"m", base)
        if m_m:
            scale *= SI_PREFIX[m_m.group(1)] ** pwr
            continue
        if qtype == "S":
            m_V = re.fullmatch(P_RE + r"V", base)
            if m_V:
                scale *= SI_PREFIX[m_V.group(1)] ** pwr
        elif qtype in ("kappa", "PF"):
            m_W = re.fullmatch(P_RE + r"W", base)
            if m_W:
                scale *= SI_PREFIX[m_W.group(1)] ** pwr
        elif qtype == "sigma":
            m_S = re.fullmatch(P_RE + r"S", base)
            m_O = re.fullmatch(P_RE + r"(?:Ω|Ohm|ohm)", base)
            if m_S:
                scale *= SI_PREFIX[m_S.group(1)] ** pwr
            elif m_O:
                scale *= SI_PREFIX[m_O.group(1)] ** pwr
    return scale, has_K2


def read_leaf(node):
    if isinstance(node, dict):
        if "value" in node and node["value"] is not None:
            try:
                return float(node["value"]), str(node.get("unit", "") or "")
            except (TypeError, ValueError):
                return None, ""
        for k in node:
            if any(t in k.lower() for t in ("avg", "iso", "mean")):
                v, u = read_leaf(node[k])
                if v is not None:
                    return v, u
    return None, ""


def main():
    parser = argparse.ArgumentParser(description="Validate universal Lorenz bounds on Materials Project VASP+BoltzTraP data.")
    parser.add_argument("--max-crystals", type=int, default=5000, help="Maximum unique crystals to fetch.")
    parser.add_argument("--out-dir", default="results_stage_b", help="Output directory for CSV/JSON summary.")
    args = parser.parse_args()

    api_key = os.environ.get("MP_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Environment variable MP_API_KEY is not set. Run: export MP_API_KEY='your_key'", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"X-API-KEY": api_key, "Accept": "application/json"})

    seen, rows = set(), []
    n_pages = math.ceil(args.max_crystals / 100)
    for pg in range(1, n_pages + 1):
        resp = sess.get(
            "https://contribs-api.materialsproject.org/contributions/",
            params={"project": "carrier_transport", "page": pg, "per_page": 100, "_fields": "id,identifier,formula,data"},
            timeout=45,
        )
        if resp.status_code != 200:
            break
        data_list = resp.json().get("data", [])
        if not data_list:
            break
        for c in data_list:
            cid = str(c.get("id") or c.get("identifier"))
            if cid in seen:
                continue
            seen.add(cid)
            d = c.get("data") or {}
            # Strictly simultaneous top-level fields (explicitly excludes atMax/atMin)
            for carrier in ("n", "p"):
                sv, su = read_leaf((d.get("S") or {}).get(carrier))
                kv, ku = read_leaf((d.get("kappa") or d.get("κ") or d.get("κₑ") or {}).get(carrier))
                sigv, sigu = read_leaf((d.get("sigma") or d.get("σ") or {}).get(carrier))
                pfv, pfu = read_leaf((d.get("PF") or {}).get(carrier))
                mv, _ = read_leaf((d.get("m") or {}).get(carrier))
                if sv is None or kv is None or kv <= 0:
                    continue
                S_SI = sv * parse_unit_scale(su, "S")[0]
                K_SI = kv * parse_unit_scale(ku, "kappa")[0]
                sig_SI = (sigv * parse_unit_scale(sigu, "sigma")[0]) if (sigv and sigv > 0) else None
                pf_SI = (pfv * parse_unit_scale(pfu, "PF")[0]) if (pfv and pfv > 0) else None
                if sig_SI is None and pf_SI is not None and abs(S_SI) > 1e-9:
                    sig_SI = pf_SI / (S_SI ** 2)
                if sig_SI is None or sig_SI <= 0:
                    continue
                L_dim = (K_SI / (sig_SI * 300.0)) / L_UNIT_SI
                if 0.0 < L_dim < 1e4:
                    rows.append({
                        "material_id": decode_mp_b26(str(c.get("identifier", ""))),
                        "formula": str(c.get("formula", "")),
                        "carrier": carrier,
                        "is_metal": str(d.get("metal", "")).strip().lower() == "yes",
                        "S_V_K": S_SI,
                        "L_dimless": L_dim,
                        "L_KS_dimless": float(kim_snyder_lorenz(S_SI, unit="dimless")),
                        "m_eff": float(mv) if (mv is not None and mv > 0) else np.nan,
                    })

    df = pd.DataFrame(rows).drop_duplicates(subset=["material_id", "carrier"])
    audit = audit_transport_dataframe(df, L_col="L_dimless", S_col="S_V_K", m_eff_col="m_eff")
    df.to_csv(os.path.join(args.out_dir, "mp_boltztrap_validation.csv"), index=False)
    with open(os.path.join(args.out_dir, "stage_b_summary.json"), "w", encoding="utf-8") as f:
        json.dump(audit["summary"], f, indent=2)
    print(json.dumps(audit["summary"], indent=2))


if __name__ == "__main__":
    main()
