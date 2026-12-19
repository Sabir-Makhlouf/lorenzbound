# lorenzbound

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Code Style: Reproducible](https://img.shields.io/badge/reproducibility-verified-brightgreen.svg)](#reproducibility)

**`lorenzbound`** is a lightweight Python diagnostic library and reproducible computational verification suite for **universal lower bounds on the electronic Lorenz number** $L = \kappa_e / (\sigma T)$ in linear elastic Boltzmann--Landauer transport across arbitrary monotonic band structures and bipolar gapped semiconductors.

---

## Scientific Overview

While the classical Wiedemann--Franz law fixes the Lorenz number of degenerate metals at the Sommerfeld constant $L_0 = (\pi^2/3)(k_B/e)^2 \approx 2.443 \times 10^{-8}\,\mathrm{W\,\Omega\,K^{-2}}$, real semiconductors and semimetals exhibit dramatic deviations in both the unipolar non-degenerate and bipolar regimes.

For any conductor whose transport distribution function $\Sigma(E) \ge 0$ is non-decreasing into the conduction band ($E \ge E_c$) and non-increasing into the valence band ($E \le E_v$) across a band gap $E_g = E_c - E_v \ge 0$, the following parameter-free, mathematically sharp inequalities hold:

1. **Universal Monotonic Single-Band Floor**
   $$L > \left(\frac{k_B}{e}\right)^2 = \frac{3}{\pi^2} L_0 \approx 0.7426 \times 10^{-8}\;\mathrm{W\,\Omega\,K^{-2}}$$

2. **Sharp Bipolar Gapped Lower Bounds** (with fractional electron conductivity $p_c = \sigma_n / \sigma$ and thermal shift $m(t) = (1+e^t)\ln(1+e^{-t}) > 1$)
   $$L > \left(\frac{k_B}{e}\right)^2 \left[1 + p_c(1 - p_c)\left(\frac{E_g}{k_B T} + m(x_c) + m(-x_v)\right)^2\right] > \left(\frac{k_B}{e}\right)^2 \left[1 + p_c(1 - p_c)\left(\frac{E_g}{k_B T} + 2\right)^2\right]$$

3. **Observable-Only ($p_c$-Free) Bound** (using mean transport energy $\langle E \rangle = \mu - e S T$)
   $$L > \left(\frac{k_B}{e}\right)^2 + \frac{1}{e^2 T^2}\Big[(E_c + k_B T - \langle E\rangle)(\langle E\rangle - E_v + k_B T)\Big]_+$$

4. **Universal Monotonic Electronic Figure-of-Merit Ceiling**
   $$ZT_e \equiv \frac{S^2}{L} < \left(\frac{eS}{k_B}\right)^2$$

### Key Capabilities
- **Exact Analytical Evaluation:** Machine-precision, overflow-safe implementations of $m(t)$, tight/universal bipolar lower bounds, $p_c$-free observable bounds, and $ZT_e$ ceilings.
- **Automated DFT / BoltzTraP2 Sanity Auditing:** Rapidly screens calculated transport tables to flag sub-$(k_B/e)^2$ channels arising from ultra-flat bands ($W < 6.45\,k_B T$), resonant non-monotonic peaks, or under-converged $k$-mesh interpolations.
- **Full Numerical Verification Suite:** Reproduces the cancellation-free hazard-rate lemma audit, $200{,}000$-trial Monte Carlo stress tests, $120$ global adversarial optimization attacks, finite-bandwidth tight-binding thresholds, and high-throughput Materials Project VASP+BoltzTraP validation.

---

## Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/<your-username>/lorenzbound.git
cd lorenzbound
pip install -r requirements.txt
pip install -e .
```

**Dependencies:** Python $\ge 3.9$, `numpy`, `scipy`, `pandas`, `matplotlib`, `requests`.

---

## Quickstart Usage

```python
from lorenzbound import (
    single_band_floor,
    bipolar_universal_bound,
    observable_only_bound,
    zte_monotonic_ceiling,
)

# 1. Universal monotonic floor in SI units (W Ohm K^-2)
print("Universal floor (SI):", single_band_floor(unit="SI"))

# 2. Universal bipolar lower bound for Si (Eg = 1.12 eV, T = 800 K, pc = 0.5)
L_bip = bipolar_universal_bound(Eg_eV=1.12, T_K=800.0, pc=0.5, unit="dimless")
print(f"Si (800 K) universal bipolar lower bound: {L_bip:.2f} (kB/e)^2")

# 3. Observable-only (pc-free) lower bound at mid-gap (S = 0 uV/K)
L_obs = observable_only_bound(Eg_eV=1.12, T_K=800.0, S_V_K=0.0, mu_eV=0.56, unit="dimless")
print(f"Si (800 K) observable-only lower bound:   {L_obs:.2f} (kB/e)^2")

# 4. Electronic figure-of-merit ceiling for |S| = 250 uV/K
print(f"Monotonic ZTe ceiling at 250 uV/K:        {zte_monotonic_ceiling(250e-6):.2f}")
```

### Auditing a BoltzTraP / DFT Transport Table

```python
import pandas as pd
from lorenzbound import audit_transport_dataframe

df = pd.DataFrame({
    "material_id": ["mat-1", "mat-2", "mat-3"],
    "L_dimless": [2.45, 3.29, 0.42],
    "S_V_K": [-220e-6, -15e-6, 480e-6],
    "m_eff": [0.85, 1.10, 85.0],
})

report = audit_transport_dataframe(df, L_col="L_dimless", S_col="S_V_K", m_eff_col="m_eff")
print(report["summary"])
print(report["flagged_rows"])
```

---

## Reproducibility

### 1. Run Unit Tests
```bash
pytest -v
```

### 2. Stage A — Analytical Lemma, Monte Carlo (200k), Adversarial Attacks (120) & Benchmarks
```bash
# Fast smoke run (~10 seconds)
python scripts/run_theoretical_verification.py --fast --out-dir results_stage_a

# Full verification run (200,000 MC trials + 120 adversarial attacks)
python scripts/run_theoretical_verification.py --out-dir results_stage_a
```

### 3. Stage B — High-Throughput VASP+BoltzTraP Validation (Materials Project API)
Obtain a free API key from the [Materials Project](https://materialsproject.org), export it as an environment variable (never hardcode credentials), and run:

```bash
export MP_API_KEY="YOUR_MATERIALS_PROJECT_API_KEY"
python scripts/run_mp_dft_validation.py --max-crystals 5000 --out-dir results_stage_b
```

---

## Repository Structure

```text
lorenzbound/
├── lorenzbound/
│   ├── __init__.py          # Public API exports
│   └── core.py              # Exact bounds, quadrature kernels & DFT audit utilities
├── scripts/
│   ├── run_theoretical_verification.py   # Stage A: Lemma, MC, adversarial & benchmarks
│   └── run_mp_dft_validation.py          # Stage B: Materials Project VASP+BoltzTraP audit
├── tests/
│   └── test_core.py         # Automated pytest verification suite
├── CITATION.cff             # Standard GitHub/Zenodo citation metadata
├── LICENSE                  # MIT License
├── pyproject.toml           # Python packaging configuration
├── requirements.txt         # Minimal scientific dependencies
├── .gitignore               # Excludes generated outputs, binaries, figures & secrets
└── README.md
```

---

## Citation

If you use this software or verification suite in academic work, please cite the archived Zenodo release (update `CITATION.cff` with the Zenodo DOI generated upon GitHub release):

```bibtex
@software{lorenzbound_zenodo,
  title   = {{lorenzbound: Exact Monotonic Lower Bounds on the Electronic Lorenz Number}},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/<your-username>/lorenzbound}
}
```

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
