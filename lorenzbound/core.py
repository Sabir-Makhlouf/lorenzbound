"""Core analytical bounds, quadrature kernels, and DFT transport diagnostics."""

from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy.special import roots_legendre

# Exact SI 2019 physical constants
KB_EV: float = 8.617333262e-5               # eV / K
KB_OVER_E_V: float = 86.17333262e-6         # V / K
KB_OVER_E_UV: float = 86.17333262           # uV / K
L_UNIT_SI: float = KB_OVER_E_V ** 2         # (k_B / e)^2 in W Ohm K^-2
L0_DIMLESS: float = (math.pi ** 2) / 3.0    # Sommerfeld limit in units of (k_B / e)^2
L0_SI: float = L0_DIMLESS * L_UNIT_SI       # 2.44300455e-8 W Ohm K^-2

_GL16_X, _GL16_W = roots_legendre(16)


def _scale_unit(val_dimless, unit: str):
    if unit == "dimless":
        return val_dimless
    if unit == "SI":
        return val_dimless * L_UNIT_SI
    raise ValueError("unit must be 'dimless' or 'SI'")


def log_neg_df(x):
    """Overflow-safe log(-df/dx) = -|x| - 2*log(1 + exp(-|x|)) for all float64 x."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    out = -ax - 2.0 * np.log1p(np.exp(-ax))
    return float(out) if np.ndim(x) == 0 else out


def m_func(t):
    """Machine-precision thermal shift m(t) = (1 + exp(t)) * log(1 + exp(-t)) > 1."""
    t_arr = np.asarray(t, dtype=np.float64)
    out = np.empty_like(t_arr)
    m_hi = t_arr > 10.0
    m_lo = t_arr < -30.0
    m_mid = ~(m_hi | m_lo)
    if np.any(m_hi):
        u = np.exp(-t_arr[m_hi])
        out[m_hi] = (
            1.0 + 0.5 * u - (1.0 / 6.0) * (u ** 2)
            + (1.0 / 12.0) * (u ** 3) - (1.0 / 20.0) * (u ** 4)
            + (1.0 / 30.0) * (u ** 5)
        )
    if np.any(m_lo):
        et = np.exp(t_arr[m_lo])
        out[m_lo] = (1.0 + et) * (-t_arr[m_lo] + np.log1p(et))
    if np.any(m_mid):
        out[m_mid] = (1.0 + np.exp(t_arr[m_mid])) * np.log1p(np.exp(-t_arr[m_mid]))
    return float(out) if np.ndim(t) == 0 else out


def m_func_excess(t):
    """Cancellation-free m(t) - 1 > 0, accurate even for large t (e.g., t = 40)."""
    t_arr = np.asarray(t, dtype=np.float64)
    out = np.empty_like(t_arr)
    m_hi = t_arr > 10.0
    if np.any(m_hi):
        u = np.exp(-t_arr[m_hi])
        out[m_hi] = (
            0.5 * u - (1.0 / 6.0) * (u ** 2)
            + (1.0 / 12.0) * (u ** 3) - (1.0 / 20.0) * (u ** 4)
            + (1.0 / 30.0) * (u ** 5)
        )
    if np.any(~m_hi):
        out[~m_hi] = m_func(t_arr[~m_hi]) - 1.0
    return float(out) if np.ndim(t) == 0 else out


def single_band_floor(unit: str = "dimless") -> float:
    """Universal monotonic single-band Lorenz floor: (k_B / e)^2."""
    return float(_scale_unit(1.0, unit))


def bipolar_tight_bound(
    Eg_eV: float,
    T_K: float,
    mu_eV: float,
    pc: float,
    Ev_eV: float = 0.0,
    unit: str = "dimless",
) -> float:
    """Sharp chemical-potential-dependent bipolar lower bound."""
    if Eg_eV < 0.0 or T_K <= 0.0:
        raise ValueError("Eg_eV must be >= 0 and T_K must be > 0")
    if not (0.0 <= pc <= 1.0):
        raise ValueError("pc must lie in [0, 1]")
    kBT = KB_EV * T_K
    Ec_eV = Ev_eV + Eg_eV
    xc = (Ec_eV - mu_eV) / kBT
    xv = (Ev_eV - mu_eV) / kBT
    eg = Eg_eV / kBT
    val = 1.0 + pc * (1.0 - pc) * ((eg + m_func(xc) + m_func(-xv)) ** 2)
    return float(_scale_unit(val, unit))


def bipolar_universal_bound(
    Eg_eV: float,
    T_K: float,
    pc: float,
    unit: str = "dimless",
) -> float:
    """Chemical-potential-independent universal bipolar lower bound with +2 k_B T offset."""
    if Eg_eV < 0.0 or T_K <= 0.0:
        raise ValueError("Eg_eV must be >= 0 and T_K must be > 0")
    if not (0.0 <= pc <= 1.0):
        raise ValueError("pc must lie in [0, 1]")
    eg = Eg_eV / (KB_EV * T_K)
    val = 1.0 + pc * (1.0 - pc) * ((eg + 2.0) ** 2)
    return float(_scale_unit(val, unit))


def observable_only_bound(
    Eg_eV: float,
    T_K: float,
    S_V_K: float,
    mu_eV: float,
    Ev_eV: float = 0.0,
    tight: bool = False,
    unit: str = "dimless",
) -> float:
    """pc-free observable lower bound using only Eg, T, mu, and measured Seebeck S (V/K)."""
    if Eg_eV < 0.0 or T_K <= 0.0:
        raise ValueError("Eg_eV must be >= 0 and T_K must be > 0")
    kBT = KB_EV * T_K
    Ec_eV = Ev_eV + Eg_eV
    xc = (Ec_eV - mu_eV) / kBT
    xv = (Ev_eV - mu_eV) / kBT
    mu_tot = -S_V_K / KB_OVER_E_V  # E[X] = -e S / k_B
    off_c = m_func(xc) if tight else 1.0
    off_v = m_func(-xv) if tight else 1.0
    val = 1.0 + max(0.0, (xc + off_c - mu_tot) * (mu_tot - (xv - off_v)))
    return float(_scale_unit(val, unit))


def zte_monotonic_ceiling(S_V_K) -> float | np.ndarray:
    """Universal monotonic electronic figure-of-merit upper bound ZTe < (e S / k_B)^2."""
    s_dim = np.asarray(S_V_K, dtype=np.float64) / KB_OVER_E_V
    out = s_dim ** 2
    return float(out) if np.ndim(S_V_K) == 0 else out


def kim_snyder_lorenz(S_V_K, unit: str = "dimless"):
    """Empirical single-parabolic-band Kim-Snyder (2015) approximation for comparison."""
    s_uV = np.abs(np.asarray(S_V_K, dtype=np.float64)) * 1e6
    L_SI = (1.5 + np.exp(-s_uV / 116.0)) * 1e-8
    out = L_SI if unit == "SI" else (L_SI / L_UNIT_SI)
    return float(out) if np.ndim(S_V_K) == 0 else out


def integrate_band_moments(xc: float, sigma_fn, extra_breaks=None, u_max_pad: float = 80.0):
    """Log-domain composite 16-pt Gauss-Legendre band moments (log_K0, mean_x, var_x)."""
    u0 = max(0.0, -float(xc))
    bp = [0.0, 0.01, 0.08, 0.35, 1.2, 3.5, 9.0, 22.0, 48.0, u_max_pad]
    if u0 > 0.0:
        bp.extend([
            max(0.0, u0 - 25.0), max(0.0, u0 - 8.0), max(0.0, u0 - 2.0),
            max(0.0, u0 - 0.4), u0, u0 + 0.4, u0 + 2.0, u0 + 8.0,
            u0 + 25.0, u0 + 50.0, u0 + u_max_pad,
        ])
    if extra_breaks is not None:
        for eb in extra_breaks:
            eb = float(eb)
            if eb >= 0.0:
                bp.extend([eb, eb + 0.3, eb + 1.5, eb + 6.0, eb + 20.0, eb + 50.0, eb + u_max_pad])
    bp_u = np.unique(np.asarray(bp, dtype=np.float64))
    nodes, weights = [], []
    for a, b in zip(bp_u[:-1], bp_u[1:]):
        if b - a < 1e-13:
            continue
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        nodes.append(mid + half * _GL16_X)
        weights.append(half * _GL16_W)
    u = np.concatenate(nodes)
    w = np.concatenate(weights)
    sig = np.broadcast_to(np.asarray(sigma_fn(u), dtype=np.float64), u.shape).copy()
    mask = (sig > 0.0) & (w > 0.0)
    if not np.any(mask):
        return -math.inf, float(xc), 0.0
    u_m, w_m, s_m = u[mask], w[mask], sig[mask]
    x_m = xc + u_m
    la = np.log(w_m) + np.log(s_m) + log_neg_df(x_m)
    am = float(np.max(la))
    wt = np.exp(la - am)
    Z = float(np.sum(wt))
    p = wt / Z
    mx = float(np.sum(p * x_m))
    vx = float(np.sum(p * ((x_m - mx) ** 2)))
    return float(am + math.log(Z)), mx, vx


def audit_transport_dataframe(
    df: pd.DataFrame,
    L_col: str = "L_dimless",
    S_col: str | None = "S_V_K",
    m_eff_col: str | None = None,
    L_is_SI: bool = False,
) -> dict:
    """Audit a DFT/BoltzTraP transport DataFrame against the monotonic universal floor."""
    work = df.copy()
    L_dim = work[L_col].astype(float) / (L_UNIT_SI if L_is_SI else 1.0)
    work["L_dimless_audit"] = L_dim
    work["below_monotonic_floor"] = L_dim < 1.0

    if S_col is not None and S_col in work.columns:
        s_dim = work[S_col].astype(float) / KB_OVER_E_V
        work["ZTe_audit"] = (s_dim ** 2) / np.maximum(L_dim, 1e-30)
        work["ZTe_ceiling"] = s_dim ** 2
        work["exceeds_ZTe_ceiling"] = work["ZTe_audit"] > work["ZTe_ceiling"]

    n_tot = len(work)
    n_breach = int(work["below_monotonic_floor"].sum())
    summary = {
        "n_total": n_tot,
        "n_compliant": n_tot - n_breach,
        "n_below_floor": n_breach,
        "compliance_pct": 100.0 * (1.0 - n_breach / max(1, n_tot)),
        "median_L_dimless": float(L_dim.median()) if n_tot > 0 else float("nan"),
    }
    if m_eff_col is not None and m_eff_col in work.columns:
        mc = work.loc[~work["below_monotonic_floor"], m_eff_col].dropna()
        mb = work.loc[work["below_monotonic_floor"], m_eff_col].dropna()
        if len(mc) > 0 and len(mb) > 0:
            summary["median_m_eff_compliant"] = float(mc.median())
            summary["median_m_eff_breach"] = float(mb.median())
            summary["m_eff_enhancement_ratio"] = float(mb.median() / mc.median())

    return {
        "summary": summary,
        "flagged_rows": work[work["below_monotonic_floor"]].sort_values("L_dimless_audit"),
    }
