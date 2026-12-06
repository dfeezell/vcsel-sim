"""Gain-curve, threshold-current and modulation post-processing (vcsel_sim/gain.py)."""
import math

import pytest

from vcsel_sim import gain


def test_coldren_table_5_1_vcsel_example():
    """Coldren 2nd ed. Table 5.1, VCSEL column: 3 x 80 A In0.2Ga0.8As/GaAs wells, 10 um x 10 um,
    g_th = 1665 cm^-1, Gamma = 0.0382, tau_p = 2.20 ps, eta_i = 0.8, eps = 1.5e-17 cm^3, I = 2.32 mA."""
    cv = gain.curve({"key": "ingaas_gaas_80A"})
    th = gain.threshold(1665, 3, 8.0, cv, eta_i=0.8, area_um2=100)
    assert th["N_th"] == pytest.approx(3.93e18, rel=2e-3)
    assert th["J_th"] == pytest.approx(575.2, rel=1e-3)            # Coldren's J = eta_i I / A
    assert th["J_th_terminal"] == pytest.approx(719, rel=1e-3)     # 575.2 / 0.8
    assert th["I_th_mA"] == pytest.approx(0.719, rel=1e-3)
    assert th["a"] == pytest.approx(5.10e-16, rel=2e-3)
    m = gain.modulation(th, 0.0382, 2.20, 1665, 2.32, eps=1.5e-17)
    assert m["N_p"] == pytest.approx(2.80e14, rel=3e-3)
    assert m["f_R_GHz"] == pytest.approx(3.418, rel=2e-3)
    assert m["K_ns"] == pytest.approx(0.250, rel=5e-3)
    # gamma = K f_R^2 + gamma_0 with the table's gamma_0 = 0.686e9 1/s gives the table's gamma = 3.60e9 1/s
    m2 = gain.modulation(th, 0.0382, 2.20, 1665, 2.32, eps=1.5e-17, gamma0=0.686e9)
    assert m2["gamma_per_ns"] == pytest.approx(3.60, rel=5e-3)


def test_inverse_relations_round_trip():
    for k in gain.LIBRARY:
        cv = gain.curve({"key": k})
        for fit in (cv["N"], cv["J"]):
            if fit:
                for g in (200.0, 1000.0, 2500.0):
                    assert gain.g_of_x(fit, gain.x_of_g(fit, g)) == pytest.approx(g, rel=1e-12)


def test_multiple_wells_scale_transparency_and_differential_gain():
    cv = gain.curve({"key": "gaas_algaas_80A"})
    t1 = gain.threshold(1000, 1, 8.0, cv, eta_i=1.0)
    t3 = gain.threshold(1000, 3, 8.0, cv, eta_i=1.0)
    assert t3["J_tr"] == pytest.approx(3 * t1["J_tr"])
    assert t3["J_th"] == pytest.approx(3 * t1["J_th"])


def test_n_route_with_abc_matches_coldren_example_4_8():
    """Example 4.8: 30 A +1% InGaAs, two-parameter N fit (g0N 4000, Ntr 3.3e18), C = 6e-29 cm^6/s:
    at g = 2600 cm^-1, N = 6.32e18 cm^-3 and the Auger current is 727 A/cm^2."""
    cv = {"label": "ex 4.8", "N": (3.3, 0.0, 4000), "J": None, "well_nm": 3.0, "ref": "", "tm": False}
    th = gain.threshold(2600, 1, 3.0, cv, eta_i=1.0, route="N", abc=(0, 0, 6e-29))
    assert th["N_th"] == pytest.approx(6.32e18, rel=2e-3)
    assert th["J_w"] == pytest.approx(727, rel=5e-3)


def test_tm_curve_and_well_width_warnings():
    th = gain.threshold(1000, 2, 6.0, gain.curve({"key": "ingaas_inp_120A_t037"}))
    assert any("TM" in w for w in th["warnings"]) and any("thick" in w for w in th["warnings"])


def test_fit_points_recovers_coldren_parameters():
    import numpy as np
    N = np.linspace(2, 8, 15)
    f = gain.fit_points(N, 1800 * np.log((N - 0.4) / 1.4))
    assert f["fit"] == pytest.approx((1.8, -0.4, 1800), rel=1e-8, abs=1e-8)
    J = np.linspace(60, 600, 12)
    f = gain.fit_points(J, 1100 * np.log((J - 10) / 40))
    assert f["fit"] == pytest.approx((50, -10, 1100), rel=1e-8, abs=1e-8)
    f2 = gain.fit_points(J, 1200 * np.log(J / 50), three=False)
    assert f2["two"] == pytest.approx((50, 1200), rel=1e-10)
