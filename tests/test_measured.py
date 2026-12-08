"""Measured-reflectance comparison / thickness-scale fit and the longitudinal mode list (vcsel_sim/measured.py)."""
import json
import os

import numpy as np
import pytest

from vcsel_sim import laser, measured as M
from vcsel_sim.structure import Structure

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def load(name):
    with open(os.path.join(EX, name)) as f:
        return Structure.from_dict(json.load(f))


def test_scale_thickness_scales_every_layer_and_not_the_media():
    s = load("gaas_850nm_high_speed_chalmers.vcsel.json")
    t = M.scale_thickness(s, 1.05)
    a = [f.thickness_nm for f in s.flatten()]
    b = [f.thickness_nm for f in t.flatten()]
    assert len(a) == len(b)
    np.testing.assert_allclose(np.array(b), 1.05 * np.array(a), rtol=1e-9)
    assert t.top.to_dict() == s.top.to_dict() and t.substrate.to_dict() == s.substrate.to_dict()


@pytest.mark.parametrize("name,s_true", [("gaas_980nm_vcsel.vcsel.json", 1.03),
                                         ("gan_418nm_4lambda_meijo2024.vcsel.json", 0.98)])
def test_fit_recovers_known_scale_from_noisy_spectrum(name, s_true):
    s = load(name)
    l0 = s.design_wavelength
    lam = np.linspace(0.85 * l0, 1.15 * l0, 801)
    Rm = M._R(M.scale_thickness(s, s_true), lam, "full_top") + np.random.default_rng(1).normal(0, 0.01, lam.size)
    r = M.compare_measured(s, lam, Rm, "full_top", fit=True)
    assert abs(r["scale"] - s_true) < 3e-4
    assert r["rms_fit"] < 0.012 < r["rms"]
    assert not r["at_edge"]


def test_features_of_a_measured_curve_track_the_scaled_design():
    s = load("gaas_850nm_high_speed_chalmers.vcsel.json")
    lam = np.linspace(720, 980, 1301)
    Rm = M._R(M.scale_thickness(s, 0.98), lam, "full_top") + np.random.default_rng(2).normal(0, 0.01, lam.size)
    r = M.compare_measured(s, lam, Rm, "full_top", fit=True)
    m, f = r["measured"], r["fitted"]
    assert abs(m["center"] - f["center"]) < 1.0
    assert m["dip"] is not None and abs(m["dip"] - f["dip"]) < 0.5      # cavity dip at about 0.98 x 850 nm
    assert abs(f["dip"] - 0.98 * 850) < 3


def test_mode_list_main_mode_matches_analysis_and_spacing_is_fabry_perot():
    s = load("gan_380nm_uv_xiamen2026.vcsel.json")
    a = laser.analyze(s).summary()
    r = M.longitudinal_modes(s, a)
    main = [m for m in r["modes"] if m["main"]]
    assert len(main) == 1
    assert abs(main[0]["wavelength"] - a["wavelength"]) < 1e-6 * a["wavelength"]
    assert abs(main[0]["g_th"] - a["threshold_gain"]) < 1e-6 * a["threshold_gain"]
    assert r["n_in_stopband"] >= 2
    # every in-stopband mode has its own converged exact threshold, higher than the main one
    for m in r["modes"]:
        if m["in_stopband"] and not m["main"]:
            assert m["g_th"] > main[0]["g_th"] and m["converged"]
    # neighbor spacing ~ lambda^2 / (2 n_g L): positive and the same order as the free spectral range
    assert 1 < r["spacing_nm"] < 20


def test_mode_list_single_mode_short_cavity():
    s = load("gaas_980nm_vcsel.vcsel.json")
    r = M.longitudinal_modes(s, laser.analyze(s).summary())
    assert r["n_in_stopband"] == 1
    assert r["next_ratio"] > 100 and r["next_ratio_is_estimate"]
    assert 30 < r["spacing_nm"] < 80


def test_mode_list_with_gain_spectrum_ranks_by_peak_gain_needed():
    s = load("gan_380nm_uv_xiamen2026.vcsel.json")
    a = laser.analyze(s).summary()
    s.active_region = {"enabled": True, "spectrum": {"mode": "shape", "peak_nm": 386.0, "fwhm_nm": 20.0,
                                                    "shape": "parabolic"}}
    r = M.longitudinal_modes(s, a)
    assert r["gain_spectrum"]
    for m in r["modes"]:
        if m.get("g_th") and m["S"] > 1e-3:
            assert abs(m["g_peak_needed"] - m["g_th"] / m["S"]) < 1e-9 * m["g_th"]
    best = r["modes"][r["lowest_threshold"]]
    assert best["g_peak_needed"] == min(m["g_peak_needed"] for m in r["modes"] if m.get("g_peak_needed"))
