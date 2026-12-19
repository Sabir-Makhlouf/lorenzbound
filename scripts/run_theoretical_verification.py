"""Stage A: Reproducible theoretical, Monte Carlo, adversarial & benchmark verification."""

import os
import json
import math
import time
import argparse
import numpy as np
import pandas as pd
from scipy import integrate, optimize
from lorenzbound import (
    KB_EV, L0_DIMLESS, log_neg_df, m_func, kim_snyder_lorenz, integrate_band_moments
)


def run_verification(n_single: int, n_bipolar: int, n_adv: int, out_dir: str, seed: int = 20261219):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    # 1. Cancellation-free Lemma 1 check on [-40, 40]
    t_grid = np.linspace(-40.0, 40.0, 161)
    min_dvar, min_dm = math.inf, math.inf
    for t in t_grid:
        if t > 30.0:
            dS = lambda y, tv=t: math.exp(-y) * (1.0 - math.exp(-y)) / (1.0 + math.exp(-tv - y))
            dm_s, _ = integrate.quad(dS, 0.0, 70.0, epsabs=1e-14, epsrel=1e-12)
            d2_s, _ = integrate.quad(lambda y: 2.0 * (y - 1.0) * dS(y), 0.0, 70.0, epsabs=1e-14, epsrel=1e-12)
            sc = math.exp(-t)
            dm, dvar = dm_s * sc, d2_s * sc - (dm_s * sc) ** 2
        else:
            et = math.exp(t)
            y_max = max(0.0, -t) + 70.0
            pts = [max(0.0, -t)] if t < 0.0 else []
            dS = lambda y, e_t=et: math.exp(-y) * (1.0 - math.exp(-y)) / (e_t + math.exp(-y))
            dm, _ = integrate.quad(dS, 0.0, y_max, points=pts, epsabs=1e-14, epsrel=1e-12, limit=250)
            d2, _ = integrate.quad(lambda y: 2.0 * (y - 1.0) * dS(y), 0.0, y_max, points=pts, epsabs=1e-14, epsrel=1e-12, limit=250)
            dvar = d2 - dm ** 2
        min_dvar = min(min_dvar, dvar)
        min_dm = min(min_dm, dm)

    # 2. Single-band monotonic Monte Carlo
    single_vars = []
    for _ in range(n_single):
        xc = float(rng.uniform(-15.0, 20.0))
        ns = int(rng.integers(1, 7))
        ju = np.sort(np.concatenate([[0.0], rng.uniform(0.02, 12.0, ns - 1)]))
        jh = 10.0 ** rng.uniform(-2.0, 2.0, ns)
        r = float(rng.uniform(0.0, 4.0))
        pa = float(10.0 ** rng.uniform(-3.0, 1.0)) if rng.random() < 0.5 else 0.0
        fn = lambda u, ju=ju, jh=jh, pa=pa, r=r: np.sum(jh[:, None] * (u[None, :] >= ju[:, None]), axis=0) + pa * (u ** r)
        _, _, vx = integrate_band_moments(xc, fn, extra_breaks=ju)
        single_vars.append(vx)
    single_vars = np.asarray(single_vars)

    # 3. Bipolar monotonic Monte Carlo
    bip_ratios = []
    for _ in range(n_bipolar):
        eg = float(rng.uniform(0.0, 20.0))
        mf = float(rng.uniform(-0.1, 1.1))
        xc, xv = eg * (1.0 - mf), -eg * mf
        rc, rv = float(rng.uniform(0.0, 3.5)), float(rng.uniform(0.0, 3.5))
        ac, av = float(10.0 ** rng.uniform(-3.0, 1.0)), float(10.0 ** rng.uniform(-3.0, 1.0))
        lkc, muc, vc = integrate_band_moments(xc, lambda u, a=ac, r=rc: 1e-4 + ((u * (1.0 + a * u)) ** r))
        lkv, muv_t, vv = integrate_band_moments(-xv, lambda u, a=av, r=rv: 1e-4 + ((u * (1.0 + a * u)) ** r))
        lkc += float(rng.uniform(-2.5, 2.5) * math.log(10.0))
        M = max(lkc, lkv)
        kc, kv = math.exp(max(lkc - M, -740.0)), math.exp(max(lkv - M, -740.0))
        pc, pv = kc / (kc + kv), kv / (kc + kv)
        L_tot = pc * vc + pv * vv + pc * pv * ((muc + muv_t) ** 2)
        b_tight = 1.0 + pc * pv * ((eg + m_func(xc) + m_func(-xv)) ** 2)
        bip_ratios.append(L_tot / b_tight)
    bip_ratios = np.asarray(bip_ratios)

    # 4. Adversarial single-band global optimization
    adv_min = math.inf
    t_knots = np.array([0.0, 0.3, 1.2, 3.5, 8.0], dtype=np.float64)
    for k in range(n_adv):
        xc = float(rng.uniform(-8.0, 16.0))
        def obj(theta):
            amps = np.exp(np.clip(theta, -16.0, 6.0))
            _, _, vx = integrate_band_moments(xc, lambda u, a=amps: np.sum(a[:, None] * (u[None, :] >= t_knots[:, None]), axis=0), extra_breaks=t_knots)
            return vx
        res = optimize.differential_evolution(obj, [(-15.0, 5.0)] * 5, maxiter=25, popsize=7, seed=seed + k, polish=True)
        adv_min = min(adv_min, float(res.fun))

    report = {
        "runtime_seconds": round(time.time() - t0, 2),
        "lemma_min_var_minus_1": float(min_dvar),
        "lemma_min_m_minus_1": float(min_dm),
        "single_band_trials": n_single,
        "single_band_violations": int(np.sum(single_vars <= 1.0)),
        "single_band_min_L": float(single_vars.min()),
        "bipolar_trials": n_bipolar,
        "bipolar_violations": int(np.sum(bip_ratios <= 1.0)),
        "bipolar_min_ratio": float(bip_ratios.min()),
        "adversarial_attacks": n_adv,
        "adversarial_min_L": float(adv_min),
    }
    with open(os.path.join(out_dir, "stage_a_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage A verification of universal monotonic Lorenz lower bounds.")
    parser.add_argument("--fast", action="store_true", help="Run fast smoke test (500 single, 500 bipolar, 5 adversarial).")
    parser.add_argument("--out-dir", default="results_stage_a", help="Directory for JSON results.")
    args = parser.parse_args()
    if args.fast:
        run_verification(500, 500, 5, args.out_dir)
    else:
        run_verification(10000, 10000, 40, args.out_dir)
