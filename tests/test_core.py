import math
import numpy as np
import pandas as pd
from lorenzbound import (
    L0_DIMLESS,
    m_func,
    m_func_excess,
    single_band_floor,
    bipolar_tight_bound,
    bipolar_universal_bound,
    observable_only_bound,
    zte_monotonic_ceiling,
    integrate_band_moments,
    audit_transport_dataframe,
)


def test_m_func_strictly_gt_one():
    # Strict float64 > 1.0 up to t = 34; cancellation-free excess strictly > 0 up to t = 40
    assert np.all(m_func(np.linspace(-40.0, 34.0, 75)) > 1.0)
    assert np.all(m_func_excess(np.linspace(-40.0, 40.0, 81)) > 0.0)
    assert abs(m_func(0.0) - 2.0 * math.log(2.0)) < 1e-14


def test_step_function_variance_bounds():
    for t in [-20.0, -5.0, 0.0, 5.0, 20.0]:
        _, mean_x, var_x = integrate_band_moments(t, lambda u: np.ones_like(u))
        assert var_x > 1.0
        assert var_x <= L0_DIMLESS + 1e-9
        assert abs((mean_x - t) - m_func(t)) < 1e-11


def test_bipolar_bounds_ordering():
    L_tight = bipolar_tight_bound(Eg_eV=1.12, T_K=800.0, mu_eV=0.56, pc=0.5)
    L_univ = bipolar_universal_bound(Eg_eV=1.12, T_K=800.0, pc=0.5)
    L_obs = observable_only_bound(Eg_eV=1.12, T_K=800.0, S_V_K=0.0, mu_eV=0.56)
    assert L_tight > L_univ >= L_obs > single_band_floor()
    assert abs(L_obs - L_univ) < 1e-9


def test_zte_ceiling_and_audit():
    assert abs(zte_monotonic_ceiling(86.17333262e-6) - 1.0) < 1e-8
    df = pd.DataFrame({
        "L_dimless": [2.5, 3.29, 0.45],
        "S_V_K": [-200e-6, -10e-6, 400e-6],
        "m_eff": [1.2, 0.9, 90.0],
    })
    rep = audit_transport_dataframe(df, L_col="L_dimless", S_col="S_V_K", m_eff_col="m_eff")
    assert rep["summary"]["n_total"] == 3
    assert rep["summary"]["n_below_floor"] == 1
    assert len(rep["flagged_rows"]) == 1
