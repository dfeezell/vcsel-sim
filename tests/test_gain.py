"""Gain-curve, threshold-current and modulation post-processing (vcsel_sim/gain.py)."""
import math
import pathlib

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


def test_spectral_factor_shapes_and_measured():
    S, i = gain.spectral_factor({"mode": "shape", "peak_nm": 970, "fwhm_nm": 40}, 980)
    assert S == pytest.approx(1 - 0.5 * 0.25) and i["detuning_nm"] == pytest.approx(10)
    S, _ = gain.spectral_factor({"mode": "shape", "peak_nm": 970, "fwhm_nm": 40, "shape": "lorentzian"}, 990)
    assert S == pytest.approx(0.5)                     # half maximum at FWHM/2
    S, _ = gain.spectral_factor({"mode": "shape", "peak_nm": 970, "fwhm_nm": 40, "dlam_dT": 0.3, "T_ref": 23}, 980, 56.333333333)
    assert S == pytest.approx(1.0)                     # +33.3 K x 0.3 nm/K moves the peak onto the mode
    S, i = gain.spectral_factor({"mode": "measured", "lam": [950, 960, 970, 980, 990], "g": [-200, 500, 1000, 800, 0]}, 975)
    assert S == pytest.approx(0.9) and i["peak_nm"] == 970
    with pytest.raises(ValueError):
        gain.spectral_factor({"mode": "measured", "lam": [950, 960, 970], "g": [1, 2, 1]}, 980)
    assert gain.spectral_factor({"mode": "off"}, 980)[0] == 1.0


def test_detuning_raises_threshold_current_through_peak_gain():
    """With S < 1 the well's peak gain must reach g_th/S: J_th equals the on-peak J_th at gain g_th/S."""
    import json
    from vcsel_sim import api
    d = json.loads((pathlib.Path(__file__).resolve().parent.parent / "examples" / "gaas_980nm_vcsel.vcsel.json").read_text())
    d["active_region"] = {"enabled": True, "curve": {"key": "ingaas_gaas_80A"}, "diameter_um": 10}
    r0 = json.loads(api.run_analysis(json.dumps(d)))["results"]
    d["active_region"]["spectrum"] = {"mode": "shape", "peak_nm": 960, "fwhm_nm": 50}
    r1 = json.loads(api.run_analysis(json.dumps(d)))["results"]
    t0, t1 = r0["active_model"]["threshold"], r1["active_model"]["threshold"]
    S = t1["spectrum"]["S"]
    assert 0 < S < 1 and t1["g_peak"] == pytest.approx(t0["g_th"] / S)
    assert t1["J_th"] > t0["J_th"] and t1["a"] == pytest.approx(S * t1["a_peak"])
    cv = gain.curve({"key": "ingaas_gaas_80A"})
    assert t1["J_th"] == pytest.approx(gain.threshold(t0["g_th"] / S, t0["n_wells"], t0["well_nm"], cv)["J_th"])


def test_N_route_without_abc_reports_density_only():
    """The g(N) route with A = B = C = 0 cannot give a current: N_th is reported, no I_th, and it says why."""
    from vcsel_sim import gain
    cv = gain.curve({"key": "ingan_25A_farrell"})
    th = gain.threshold(1200.0, 5, 3.0, cv, eta_i=0.8, diameter_um=10, route="N", abc=(0.0, 0.0, 0.0))
    assert th["N_th"] > 0 and th.get("needs_abc")
    assert "I_th_mA" not in th and "J_th" not in th
    assert any("A, B and C" in w for w in th["warnings"])
