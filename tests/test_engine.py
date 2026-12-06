"""Physics sanity checks that do not depend on Vertical."""
import json
import pathlib

import numpy as np
import pytest

from vcsel_sim import api, materials, laser, templates
from vcsel_sim.structure import Structure, Layer, Group

EX = pathlib.Path(__file__).resolve().parent.parent / "examples"


def test_quarter_wave_dbr_peak_reflectance():
    """N-pair quarter-wave stack: R = ((1 - q)/(1 + q))^2, q = (n0/ns) (nL/nH)^(2N)."""
    nH, nL, n0, ns, lam, N = 3.5, 3.0, 1.0, 3.5, 980.0, 10
    s = Structure(name="qw", design_wavelength=lam,
                  top=Layer(name="air", material="Generic", index_mode="fixed", n_real=n0),
                  substrate=Layer(name="sub", material="Generic", index_mode="fixed", n_real=ns),
                  stack=[Group(name="DBR", repeats=N, children=[
                      Layer(name="H", material="Generic", index_mode="fixed", n_real=nH, thickness=0.25, thickness_unit="waves"),
                      Layer(name="L", material="Generic", index_mode="fixed", n_real=nL, thickness=0.25, thickness_unit="waves")])])
    spec = laser.reflectance_spectrum(s, lam, lam, 1, "full_top")
    q = (n0 / ns) * (nL / nH) ** (2 * N)
    assert spec["R"][0] == pytest.approx(((1 - q) / (1 + q)) ** 2, rel=1e-10)
    assert spec["R"][0] + spec["T"][0] == pytest.approx(1.0, abs=1e-12)    # lossless


def test_energy_conservation_lossless_spectrum():
    s = templates.dielectric_dbr()
    spec = laser.reflectance_spectrum(s, 500, 1500, 201, "full_top")
    ok = ~np.isnan(spec["R"])
    assert np.all(spec["R"][ok] + spec["T"][ok] <= 1 + 1e-9)


def test_design_json_round_trip():
    d = json.loads((EX / "gaas_980nm_vcsel.vcsel.json").read_text())
    s = Structure.from_dict(d)
    assert Structure.from_dict(s.to_dict()).to_dict() == s.to_dict()


def test_templates_lase_near_design_wavelength():
    for name in ("gaas_980", "algaas_850"):
        s = getattr(templates, name)()
        a = laser.analyze(s)
        assert a.converged
        assert abs(a.wavelength - s.design_wavelength) < 0.5
        assert a.rt_gain == pytest.approx(a.rt_loss + a.rt_transmission, rel=1e-6)


def test_tune_cavity_recovers_design_wavelength():
    s = templates.gaas_980()
    for L in laser._marked_layers(s):
        L.thickness = 0.45
    rep = laser.tune_marked(s)
    assert rep["converged"] and abs(rep["resonance"] - 980.0) < 1e-3


def test_reflectance_from_absorbing_substrate_blanks_only_absorbing_band():
    s = templates.gaas_980()
    spec = laser.reflectance_spectrum(s, 833, 1127, 295, "full_bottom")
    bad = np.isnan(spec["R"])
    assert bad.any() and not bad.all()
    assert spec["wavelength"][bad].max() < 875          # GaAs band edge ~871 nm


def test_material_values():
    # GaAs ~3.52 near 980 nm (Afromowitz); SiO2 1.4507 at 980 nm (Malitson)
    assert materials.index("AlGaAs", 980.0, 0.0).real == pytest.approx(3.52, abs=0.02)
    assert materials.index("SiO2", 980.0).real == pytest.approx(1.4507, abs=2e-3)
    assert materials.bandgap("AlGaAs", 0.0) == pytest.approx(1.424, abs=0.01)


def test_api_returns_json_without_nan():
    d = (EX / "gaas_980nm_vcsel.vcsel.json").read_text()
    out = api.run_analysis(d, "{}")
    assert "NaN" not in out and json.loads(out)["ok"]


def test_coldren_penetration_depth_limits():
    from vcsel_sim.cavity import coldren_leff
    n1, n2, lam = 2.95, 3.52, 980.0
    period = lam / 4 / n1 + lam / 4 / n2
    big = coldren_leff(n1, n2, 400, period)
    r = (n2 - n1) / (n2 + n1)
    # long-mirror limit of A7.25: m_eff -> 1/tanh(ln(n2/n1)) = (x^2+1)/(x^2-1), x = n2/n1
    x = n2 / n1
    m_inf = (x * x + 1) / (x * x - 1)
    assert big["L_eff"] == pytest.approx(0.5 * period * (m_inf / (1 + r * r) - 0.5), rel=1e-9)
    assert big["L_eff"] == pytest.approx(period / (4 * r) - period / 4, rel=0.01)   # ~ Lambda/4r - Lambda/4
    assert big["L_eff_tanh"] == pytest.approx(period / (4 * r), rel=1e-6)


def test_cavity_report_ece577():
    from vcsel_sim.vrt import read_vrt
    from vcsel_sim import cavity
    s = read_vrt((EX / "ECE577_Final_Project_DF.vrt").read_bytes())
    a = laser.analyze(s)
    rep = cavity.cavity_report(laser.Model(s), a)
    K = rep["coldren"]
    assert rep["complete"]
    assert K["L"] == pytest.approx(rep["L_cav"] + K["L_eff_top"] + K["L_eff_bottom"])
    assert K["modal_gain"] == pytest.approx(K["alpha_i"] + K["alpha_m"], rel=1e-9)   # self-consistency (linear)
    assert K["alpha_m"] == pytest.approx(a.rt_transmission / (2 * K["L"] * 1e-7), rel=1e-9)   # linear form
    assert abs(2 * K["chi"] - round(2 * K["chi"])) < 0.15        # close to a half-wave multiple


def test_dbr_designer_matches_analytic():
    r = json.loads(api.dbr_design(json.dumps({
        "lambda0": 980, "pairs": 20, "first": {"material": "AlGaAs", "x": 0.9}, "second": {"material": "AlGaAs", "x": 0},
        "incident": {"material": "AlGaAs", "x": 0}, "exit": {"material": "AlGaAs", "x": 0}})))
    assert r["ok"]
    assert r["at_design"]["R"] == pytest.approx(r["R_analytic"], rel=1e-9)
    assert r["pairs_needed"]["0.99"] == next(i + 1 for i, v in enumerate(r["R_vs_pairs"]) if v >= 0.99)


def test_exact_round_trip_model():
    from vcsel_sim.vrt import read_vrt
    from vcsel_sim import cavity
    s = read_vrt((EX / "ECE577_Final_Project_DF.vrt").read_bytes())
    lin = laser.analyze(s)
    ex = laser.analyze(s, rt_model="exact")
    assert ex.threshold_gain == lin.threshold_gain                       # the solve itself is unchanged
    assert ex.R_top == pytest.approx(1 - ex.rt_transmission_top)
    assert lin.R_top == pytest.approx(np.exp(-lin.rt_transmission_top))
    assert 0 < ex.alpha_i / lin.alpha_i - 1 < 0.01                        # -ln(1-x) > x, small difference
    K = cavity.cavity_report(laser.Model(s), ex)["coldren"]
    assert K["alpha_total"] == pytest.approx(K["alpha_i"] + K["alpha_m"], rel=1e-12)
    assert K["modal_gain"] == pytest.approx(K["confinement"] * ex.threshold_gain, rel=1e-12)
    assert ex.modal_gain == pytest.approx(ex.confinement * ex.threshold_gain, rel=1e-12)   # Gamma g_th in both modes
    assert ex.alpha_total == pytest.approx(ex.alpha_i + ex.alpha_m, rel=1e-12)
    assert ex.alpha_total > ex.modal_gain                                  # -ln(1-x) > x
    assert K["alt"]["rt_model"] == "linear"


def test_inalgaas_mondry():
    # Al0.48In0.52As (X = 1) at 1550 nm from the Mondry et al. (1992) Sellmeier fit
    assert materials.index("InAlGaAs", 1550.0, 1.0).real == pytest.approx(3.1997, abs=1e-3)
    # index rises toward the GaInAs end and is above InP at the same wavelength
    assert materials.index("InAlGaAs", 1550.0, 0.3).real > materials.index("InAlGaAs", 1550.0, 1.0).real
    assert materials.bandgap("InAlGaAs", 1.0) == pytest.approx(1.45)


def test_algainp_and_ingaasp_match_vertical():
    # values read from Vertical's layer dialog at 980 nm
    assert materials.index("AlGaInP", 980.0, 0.0).real == pytest.approx(3.25885, abs=2e-5)
    assert materials.index("AlGaInP", 980.0, 0.3).real == pytest.approx(3.12045, abs=2e-5)
    assert materials.bandgap("InGaAsP_xy", 0.42, 0.2) == pytest.approx(1.53714, abs=1e-5)


def test_algainp_adachi():
    # Adachi et al. (1994): A + B = eps_inf = 9.39 - 0.85z, and n(Ga0.5In0.5P) near the gap above 3.5
    lam_long = 1e6
    for x in (0.0, 0.255, 0.51):
        z = x / 0.51
        assert materials.index("AlGaInP_Adachi", lam_long, x).real ** 2 == pytest.approx(9.39 - 0.85 * z, abs=0.01)
    assert materials.index("AlGaInP_Adachi", 1033.0, 0.0).real == pytest.approx(3.1977, abs=1e-3)
    assert 3.5 < materials.index("AlGaInP_Adachi", 650.0, 0.0).real < 3.6


def test_algaas_gehrsitz():
    import numpy as np
    from vcsel_sim.structure import Structure
    g = lambda lam, x, T: complex(np.ravel(materials.algaas_gehrsitz(lam, x, 0.0, T))[0]).real
    # Fig. 5 of the paper (x = 0.334, 23 C) and Fig. 4 (AlAs near 800 nm)
    assert g(730, 0.334, 23) == pytest.approx(3.462, abs=3e-3)
    assert g(830, 0.334, 23) == pytest.approx(3.370, abs=3e-3)
    assert g(800, 1.0, 23) == pytest.approx(3.005, abs=3e-3)
    # GaAs gap at 23 C and blank above it
    assert materials.eg_gaas_proctor(296.15) == pytest.approx(1.424, abs=3e-3)
    assert np.isnan(g(850, 0.0, 23))
    # dn/dT near 1 um of the same order as Talghader & Smith (2.67e-4 GaAs, 1.43e-4 AlAs)
    assert 2.5e-4 < (g(1000, 0, 73) - g(1000, 0, 23)) / 50 < 3.8e-4
    assert 1.1e-4 < (g(1000, 1, 73) - g(1000, 1, 23)) / 50 < 1.6e-4
    # temperature round-trips through the design JSON
    assert Structure.from_dict(Structure(temperature=85.0).to_dict()).temperature == 85.0


def test_thermal_tuning_gehrsitz():
    import json
    from vcsel_sim import templates, api
    d = templates.gaas_980().to_dict()

    def sw(o):
        if isinstance(o, dict):
            if o.get("material") == "AlGaAs":
                o["material"] = "AlGaAs_Gehrsitz"
            for v in o.values():
                sw(v)
        elif isinstance(o, list):
            for v in o:
                sw(v)
    sw(d)
    lam = []
    for T in (23.0, 73.0):
        d["temperature"] = T
        lam.append(json.loads(api.run_analysis(json.dumps(d)))["results"]["wavelength"])
    # GaAs/AlGaAs VCSEL resonances move about 0.06-0.07 nm/K
    assert 0.05 < (lam[1] - lam[0]) / 50 < 0.08


def test_absorption_from_doping():
    from vcsel_sim import fca
    from vcsel_sim.structure import Layer
    L = Layer(material="AlGaAs", x=0.9, layer_type="p-type", doping=1e18, absorption=11.5, absorption_mode="doping")
    assert abs(float(L.alpha(980.0)) - 7.0) < 1e-9                       # Casey 1978: 7e-18 p
    L.layer_type = "n-type"
    assert abs(float(L.alpha(980.0)) - 3.0) < 1e-9
    L.sigma_fc = 5e-18                                                     # user override
    assert abs(float(L.alpha(980.0)) - 5.0) < 1e-9
    L.absorption_mode = "manual"
    assert float(L.alpha(980.0)) == 11.5
    s = fca.sigma("InP", "p", [1300.0, 1500.0])                            # Casey & Carter 1984
    assert abs(s[0] - 14e-18) < 1e-30 and abs(s[1] - 20e-18) < 1e-30
    act = Layer(material="InGaAs", layer_type="active", doping=1e18, absorption=2.0, absorption_mode="doping")
    assert float(act.alpha(980.0)) == 2.0                                  # active layers stay manual


def test_doping_absorption_literature_values():
    from vcsel_sim import fca
    from vcsel_sim.structure import Layer
    assert abs(fca.sigma("GaN", "n", 450.0) - 0.587e-18) < 0.01e-18        # Kioupakis APEX 2010, E perp c
    assert fca.sigma("GaN", "p", 450.0) == 1e-17                           # Sizov 2013 per activated Mg
    assert abs(fca.sigma("GaN", "p", 520.0, "kioupakis") - 1.38e-18) < 0.02e-18
    assert abs(fca.sigma("InGaAsP", "p", 1600.0) - 25e-18) < 1e-30          # Henry 1983
    L = Layer(material="InP", layer_type="p-type", doping=5e17, absorption_mode="doping")
    assert abs(float(L.alpha(1300.0)) - 7.0) < 1e-9


def test_n_inp_walukiewicz():
    from vcsel_sim import fca
    # Table III at 10 um, 1e18: 24.22 + 3.699 + 47.01 cm^-1
    assert abs(float(fca.sigma("InP", "n", 10000.0, N=1e18)) * 1e18 - 74.93) < 0.05
    s = float(fca.sigma("InGaAsP", "n", 1550.0, N=1e18))
    assert 0.6e-18 < s < 0.8e-18


def test_stopband_threshold_grows_with_pairs():
    import json
    from vcsel_sim import api
    w = []
    for m in (10, 20, 30):
        o = {"lambda0": 980, "pairs": m, "first": {"material": "AlGaAs", "x": 0.9}, "second": {"material": "AlGaAs", "x": 0},
             "incident": {"material": "AlGaAs", "x": 0}, "exit": {"material": "AlGaAs", "x": 0}, "points": 2001}
        w.append(json.loads(api.dbr_design(json.dumps(o)))["stopband"]["width_nm"])
    assert w[0] == 0 and 0 < w[1] < w[2] < 99.4


def _graded_980(gt=20.0, profile="linear", keep=True):
    d = json.loads(api.template("gaas_980")); d = d.get("design", d)
    for it in d["stack"]:
        if it.get("kind") == "group" and it["role"] in ("top_dbr", "bottom_dbr"):
            it["grading"] = {"profile": profile, "thickness_nm": gt, "steps": 10, "keep_period": keep}
    return d


def test_grading_layers_and_bragg_period():
    from vcsel_sim.structure import graded_periods, _n_ref
    s = Structure.from_dict(_graded_980(20.0))
    g = s.stack[0]
    per = graded_periods(g, s.design_wavelength)
    assert len(per) == g.repeats
    lam = s.design_wavelength
    ot = lambda p: sum(_n_ref(L, lam) * d for (L, d, _) in p)
    ot0 = sum(_n_ref(L, lam) * L.physical_thickness(lam) for L in g.children)
    # an interior period keeps its optical thickness (Bragg wavelength unchanged)
    assert abs(ot(per[1]) - ot0) < 1e-6 * ot0
    # the grade runs monotonically from x=0 to x=0.9 between GaAs and Al0.90Ga0.10As
    xs = [L.x for (L, d, lab) in per[1] if "grade GaAs→" in lab]
    assert len(xs) == 10 and all(b > a for a, b in zip(xs, xs[1:])) and 0 < xs[0] < xs[-1] < 0.9
    # outer faces of the group stay abrupt: first layer keeps its outer half
    assert abs(per[0][0][1] - per[1][0][1] - 10.0) < 1e-9


def test_grading_raises_threshold_and_survives_save():
    from vcsel_sim.vrt_write import write_vrt
    from vcsel_sim.vrt import read_vrt
    s0 = Structure.from_dict(_graded_980(0.0))
    a0 = laser.analyze(s0)
    s = Structure.from_dict(_graded_980(20.0))
    a = laser.analyze(s)
    assert a.threshold_gain > a0.threshold_gain * 1.02            # grading lowers the mirror reflectance
    assert abs(a.wavelength - a0.wavelength) < 1.0                # Bragg period kept: resonance stays put
    s2 = Structure.from_dict(json.loads(json.dumps(s.to_dict())))
    assert abs(laser.analyze(s2).threshold_gain - a.threshold_gain) < 1e-9
    s3 = read_vrt(write_vrt(s))                                   # Vertical gets the explicit layers
    assert len(s3.flatten()) == len(s.flatten())
    assert abs(laser.analyze(s3).threshold_gain - a.threshold_gain) / a.threshold_gain < 2e-3


def test_sweep_point_matches_full_analysis():
    d = json.loads(api.template("gaas_980")); d = d.get("design", d)
    p = json.loads(api.sweep_point(json.dumps(d)))["point"]
    r = json.loads(api.run_analysis(json.dumps(d)))["results"]
    for k in ("threshold_gain", "wavelength", "slope_top", "alpha_m", "confinement"):
        assert abs(p[k] - r[k]) < 1e-9 * max(1.0, abs(r[k]))


def test_retarget_keeps_resonance_and_flags_absorption():
    import json
    from vcsel_sim import api
    d = json.dumps(templates.gaas_980().to_dict())
    r = json.loads(api.retarget_design(d, json.dumps({"wavelength": 1000})))
    assert r["ok"] and r["report"]["tune"]["converged"]
    assert abs(r["after"]["wavelength"] - 1000) < 1e-3
    assert not [c for c in r["report"]["checks"] if c["level"] == "error"]
    r = json.loads(api.retarget_design(d, json.dumps({"wavelength": 860})))
    assert any(c["level"] == "error" and "GaAs" in c["layer"] for c in r["report"]["checks"])


def test_sweep_retune_holds_wavelength():
    import json
    from vcsel_sim import api
    s = templates.gaas_980()
    s.stack[1].thickness *= 1.05                 # detune with the top spacer, re-tune with the bottom one
    o = {"retune": True, "tune_paths": [[4]], "exclude": [[1]]}
    r = json.loads(api.sweep_point(json.dumps(s.to_dict()), json.dumps(o)))
    assert r["ok"] and abs(r["point"]["wavelength"] - 980) < 1e-3 and r["point"]["retune_scale"] < 1
    o["tune_paths"] = [[1]]
    assert not json.loads(api.sweep_point(json.dumps(s.to_dict()), json.dumps(o)))["ok"]


def test_center_wells_recovers_enhancement_after_one_sided_layer():
    from vcsel_sim.retarget import center_wells
    s = templates.gaas_980()
    s.stack.insert(2, Layer(name="EBL", material="AlGaAs", x=0.9, thickness=20, thickness_unit="nm"))
    rep = center_wells(s)
    assert abs(rep["resonance"] - 980) < 1e-3
    assert rep["enhancement_after"] > rep["enhancement_before"] and rep["enhancement_after"] > 1.86


def test_alinn_and_sapphire():
    from vcsel_sim import materials as m
    n = lambda *a: complex(m.index(*a)).real
    assert abs(n("AlInN", 450, 1.0) - n("AlGaN", 450, 1.0)) < 1e-9          # AlN end point shared with AlGaN (Alam 2020)
    assert 0.2 < n("GaN", 450) - n("AlInN", 450, 0.82) < 0.35               # lattice-matched Al0.82In0.18N/GaN contrast
    assert abs(m.eg_alinn(0.0) - 0.65) < 1e-12 and abs(m.eg_alinn(1.0) - 6.015) < 1e-12
    assert abs(n("Sapphire_c", 450) - n("Al2O3", 450)) < 1e-12 and 1.77 < n("Sapphire_c", 450) < 1.79


def test_threshold_stable_for_very_high_reflectance_mirrors():
    from vcsel_sim import laser, templates
    g = []
    for n in (60, 80, 140):
        s = templates.gaas_980(); s.stack[0].repeats = n
        a = laser.analyze(s)
        assert a.converged
        assert abs(a.rt_gain - a.rt_loss - a.rt_transmission) < 1e-9 * a.rt_gain     # energy balance
        g.append(a.threshold_gain)
    assert max(g) - min(g) < 0.01 and abs(g[-1] - 289.3304) < 0.01                  # top mirror loss -> 0


def test_confinement_weighting_option():
    from vcsel_sim import laser, templates
    s = templates.gaas_980()
    a = laser.analyze(s)                                       # dispersive default
    b = laser.analyze(s, confinement_model="nondispersive")
    assert abs(a.threshold_gain - b.threshold_gain) < 1e-9 and abs(b.confinement - 0.031323) < 1e-5
    assert abs(b.confinement / a.confinement - 1.120) < 0.002              # wells non-dispersive (n_g = n)
    # the wells' n_g is n (the bulk model is singular at its gap); passive layers keep their dispersion
    from vcsel_sim import api
    import json, pathlib
    d = (pathlib.Path(__file__).parent.parent / "examples" / "gan_450nm_vcsel.vcsel.json").read_text()
    r = json.loads(api.run_analysis(d))["results"]
    rn = json.loads(api.run_analysis(d, json.dumps({"confinement_model": "nondispersive"})))["results"]
    assert 1.0 < rn["confinement"] / r["confinement"] < 1.3


def test_design_checks():
    import json
    from vcsel_sim import api, templates
    s = templates.gaas_980(); s.stack[1].thickness = -0.1
    assert "negative thickness" in json.loads(api.run_analysis(json.dumps(s.to_dict())))["error"]
    s = templates.gaas_980(); s.stack[0].children[1].x = 1.5
    assert any("outside" in w for w in json.loads(api.run_analysis(json.dumps(s.to_dict())))["results"]["warnings"])
    s = templates.gaas_980(); s.stack[2].children[1].thickness = 0
    assert "zero thickness" in json.loads(api.run_analysis(json.dumps(s.to_dict())))["error"]


def test_alox_knopp_and_ito_synowicki():
    from vcsel_sim import materials as m
    # Knopp et al., APL 73, 3512 (1998), Cauchy fit (crystalline oxide)
    for lam, n in ((450, 1.5975), (980, 1.5764), (1300, 1.5742)):
        assert abs(m.index("AlOx", lam).real - n) < 5e-4
        assert m.index("AlOx", lam).imag == 0
    # Synowicki, Thin Solid Films 313-314, 394 (1998), Fig. 3(a), bottom of film (digitized)
    for lam, n in ((450, 2.04), (600, 1.90), (980, 1.54), (1300, 1.04)):
        assert abs(m.index("ITO", lam).real - n) < 0.01
        assert m.index("ITO", lam).imag == 0


def test_gan_450_template_resonates_at_450():
    import json
    from vcsel_sim import api
    d = (EX / "gan_450nm_vcsel.vcsel.json").read_text()
    r = json.loads(api.run_analysis(d))["results"]
    assert abs(r["wavelength"] - 450) < 0.05
    assert r["enhancement"] > 1.7


def test_inp_templates_resonate_and_place_tj_on_null():
    import json
    import numpy as np
    from vcsel_sim import api
    for fn, lam in (("inp_1310nm_wafer_fused", 1310), ("inp_1310nm_all_epi", 1310),
                    ("inp_1550nm_wafer_fused", 1550), ("inp_1550nm_all_epi", 1550)):
        d = (EX / f"{fn}.vcsel.json").read_text()
        R = json.loads(api.run_analysis(d, json.dumps({"spacing_passive": 0.05, "spacing_active": 0.05})))
        r = R["results"]
        assert abs(r["wavelength"] - lam) < 0.05, fn
        assert r["enhancement"] > 1.7, fn
        assert 0 < r["threshold_gain"] < 1000, fn
        z, E = np.array(R["field"]["z"]), np.array(R["field"]["E2"])
        lt = [x for x in json.loads(api.layer_table(d))["layers"] if "(TJ)" in x["path"]]
        a, b = lt[0]["z_top_nm"], lt[-1]["z_top_nm"] + lt[-1]["thickness_nm"]
        m = (z >= a - 80) & (z <= b + 80)
        assert abs(z[m][np.argmin(E[m])] - (a + b) / 2) < 1.0, fn


def test_gan_440_stanley_meijo_template():
    import json
    from vcsel_sim import api
    d = (EX / "gan_440nm_10lambda_stanley_meijo.vcsel.json").read_text()
    r = json.loads(api.run_analysis(d))["results"]
    assert abs(r["wavelength"] - 440.1) < 0.5   # paper: 440.1 nm
    assert r["enhancement"] > 1.75   # wells centered on the peak


def test_gan_418_meijo2024_template():
    import json
    from vcsel_sim import api
    d = (EX / "gan_418nm_4lambda_meijo2024.vcsel.json").read_text()
    r = json.loads(api.run_analysis(d))["results"]
    assert abs(r["wavelength"] - 418) < 0.5   # paper: 417.7 nm, design 418 nm
    assert r["enhancement"] > 1.55


def test_meijo_gan_alinn_contrast():
    from vcsel_sim import materials as M
    g = float(M.index("GaN_Miyoshi", 440).real); a = float(M.index("AlInN_Miyoshi", 440).real)
    assert abs(g - 2.442) < 0.003 and abs(a - 2.224) < 0.003
    assert abs((g - a) / g - 0.09) < 0.003          # Meijo: 9% contrast (Shibahara et al. 2026)


def test_real_index_only_drops_table_k_and_keeps_user_alpha():
    L = Layer(name="Nb2O5", material="Nb2O5", thickness=50, thickness_unit="nm")
    n0 = complex(np.atleast_1d(L.index(418.0))[0])
    assert n0.imag > 1e-4                                  # Lemarchand table has k near the band edge
    L.real_index_only = True
    n1 = complex(np.atleast_1d(L.index(418.0))[0])
    assert n1.imag == 0 and n1.real == n0.real
    L.absorption = 100.0                                   # user's own alpha, cm^-1
    n2 = complex(np.atleast_1d(L.index(418.0))[0])
    assert abs(n2.imag - 100.0 * 1e-7 * 418.0 / (4 * np.pi)) < 1e-12
    assert Layer.from_dict(L.to_dict()).real_index_only is True
    assert Layer.from_dict({"material": "Nb2O5"}).real_index_only is False   # old files keep the table k


def test_gan_380_uv_xiamen2026_template():
    src = (pathlib.Path(__file__).parent.parent / "examples" / "gan_380nm_uv_xiamen2026.vcsel.json").read_text()
    r = json.loads(api.run_analysis(src))["results"]
    assert abs(r["wavelength"] - 380.1) < 0.3 and r["enhancement"] > 1.55
    assert 0.990 < r["R_top"] < 0.994            # paper: n-DBR T 0.777% at 380 nm


def test_algaassb_adachi_and_lattice_match():
    assert abs(materials.algaassb_y(1.0) - 0.562) < 0.002 and abs(materials.algaassb_y(0.3) - 0.529) < 0.002
    n_hi = float(materials.index("AlGaAsSb", 1550, 0.15, 0.58).real)
    n_lo = float(materials.index("AlGaAsSb", 1550, 1.0, 0.56).real)
    assert abs(n_hi - 3.541) < 0.002 and abs(n_lo - 3.131) < 0.002      # Adachi (1987) eq. 14


def test_inp_1550_sb_template():
    r = json.loads(api.run_analysis((EX / "inp_1550nm_sb_dbr_ucsb.vcsel.json").read_text()))["results"]
    assert abs(r["wavelength"] - 1550) < 0.5 and r["enhancement"] > 1.85
    assert 0.975 < r["R_bottom"] < 0.99           # measured bottom DBR transmission 1.2%; model 1.8%


def test_inp_1310_sb_dissertation_template():
    r = json.loads(api.run_analysis((EX / "inp_1310nm_sb_dbr_ucsb.vcsel.json").read_text()))["results"]
    assert abs(r["wavelength"] - 1310) < 0.2          # re-tuned from the as-grown 1305 nm (measured 1304 nm)
    assert r["enhancement"] > 1.8 and r["ext_eff_bottom"] > 0.9 * 0.8      # eta_i = 0.8 (default)


def _centered(d, R, kind, pred, win=60):
    import numpy as np
    z, E = np.array(R["field"]["z"]), np.array(R["field"]["E2"])
    rows = [l for l in json.loads(api.layer_table(json.dumps(d)))["layers"] if pred(l)]
    out = []
    for l in rows:
        c = (l["z_top_nm"] + l["z_bottom_nm"]) / 2
        m = (z > c - win) & (z < c + win)
        zz = z[m][np.argmax(E[m]) if kind == "max" else np.argmin(E[m])]
        out.append(zz - c)
    return out


@pytest.mark.parametrize("f,lam", [("gaas_680nm_red_algainp_nycu2022", 680), ("gaas_795nm_rb_single_mode_ciomp2022", 795),
                                   ("gaas_850nm_high_speed_chalmers", 850), ("gaas_940nm_15junction_xiao2024", 940)])
def test_gaas_published_templates(f, lam):
    s = (EX / (f + ".vcsel.json")).read_text()
    d = json.loads(s)
    R = json.loads(api.run_analysis(s, json.dumps({"spacing_passive": 0.1, "spacing_active": 0.1})))
    r = R["results"]
    assert abs(r["wavelength"] - lam) < 0.1 and r["enhancement"] > 1.75
    # every oxide layer sits on a standing-wave null
    assert all(abs(o) < 2.0 for o in _centered(d, R, "min", lambda l: "oxide" in l["name"], 30))
    if "15junction" in f:
        assert sum(1 for l in json.loads(api.layer_table(s))["layers"] if l["type"] == "active") == 45
        import numpy as np
        z, E = np.array(R["field"]["z"]), np.array(R["field"]["E2"])
        for l in json.loads(api.layer_table(s))["layers"]:
            if "n++" in l["name"]:          # tunnel-junction interface (n++ / p++) on a null
                c = l["z_bottom_nm"]
                m = (z > c - 20) & (z < c + 20)
                assert abs(z[m][np.argmin(E[m])] - c) < 2.0


def test_center_wells_keeps_an_already_centered_design():
    s = (EX / "gaas_795nm_rb_single_mode_ciomp2022.vcsel.json").read_text()
    c = json.loads(api.center_wells(s, 795.0))
    assert c["ok"]
    rep = c["report"]
    assert rep["enhancement_after"] >= rep["enhancement_before"] - 1e-9
    assert all(abs(a["new"] - a["old"]) < 0.01 for a in rep["above"])


def test_graded_layer_expands_like_explicit_steps():
    """A composition-graded layer is one stack item computed as `steps` equal sub-layers."""
    from vcsel_sim.vrt_write import write_vrt
    from vcsel_sim.vrt import read_vrt
    g = Layer(name="grade", material="AlGaAs_Gehrsitz", x=0.1, thickness=20, thickness_unit="nm", layer_type="p-type",
              doping=2e18, grade={"x_bottom": 0.9, "steps": 4, "profile": "linear"})
    subs = g.sublayers(980.0)
    assert [round(L.x, 12) for L, d in subs] == [0.2, 0.4, 0.6, 0.8]
    assert all(abs(d - 5.0) < 1e-12 and L.doping == 2e18 and L.grade is None for L, d in subs)
    s = templates.gaas_980()
    s.stack.insert(1, g)
    explicit = s.copy()
    explicit.stack[1:2] = [Layer(name=f"g{j}", material="AlGaAs_Gehrsitz", x=x, thickness=5, thickness_unit="nm",
                                 layer_type="p-type", doping=2e18) for j, x in enumerate([0.2, 0.4, 0.6, 0.8])]
    a, b = laser.analyze(s), laser.analyze(explicit)
    assert abs(a.wavelength - b.wavelength) < 1e-9 and abs(a.threshold_gain - b.threshold_gain) < 1e-9 * b.threshold_gain
    s2 = Structure.from_dict(json.loads(json.dumps(s.to_dict())))   # survives save / load
    assert s2.stack[1].grade == g.grade and len(s2.flatten()) == len(s.flatten())
    s3 = read_vrt(write_vrt(s))                                    # Vertical gets the explicit sub-layers
    assert len(s3.flatten()) == len(s.flatten())
    # given in waves: the optical thickness of the whole grade is the value in waves
    w = Layer(material="AlGaAs_Gehrsitz", x=0.1, thickness=0.25, thickness_unit="waves", grade={"x_bottom": 0.9, "steps": 10})
    ot = sum(float(np.real(L.index(980.0))) * d for L, d in w.sublayers(980.0)) / 980.0
    assert abs(ot - 0.25) < 1e-9


def test_gehrsitz_blank_above_true_direct_gap():
    """Gehrsitz AlGaAs: no index at or above the Gamma gap (Aspnes 1986), even though the fit's pole lies higher."""
    materials.set_temperature(23.0)
    eg = materials.bandgap("AlGaAs_Gehrsitz", 0.45)
    assert abs(eg - 2.0206) < 2e-3
    lam_g = 1239.842 / eg
    n = materials.index("AlGaAs_Gehrsitz", np.array([lam_g - 1, lam_g + 1, 680.0]), 0.45)
    assert np.isnan(n[0].real) and np.isfinite(n[1].real) and abs(n[2].real - 3.434) < 0.01


ALL_TEMPLATES = sorted(p.name for p in (pathlib.Path(__file__).parent.parent / "examples").glob("*.vcsel.json")
                       if p.name != "dielectric_dbr.vcsel.json")


@pytest.mark.parametrize("name", ALL_TEMPLATES)
def test_every_template_resonant_with_wells_on_peak(name):
    """Every laser template: resonance on the design wavelength, each active region centered on an |E|^2 peak,
    and notes that name the design's basis."""
    txt = (pathlib.Path(__file__).parent.parent / "examples" / name).read_text()
    d = json.loads(txt)
    assert len(d.get("notes", "")) > 100
    s = Structure.from_dict(d)
    r = json.loads(api.run_analysis(txt, json.dumps({"spacing_passive": 0.1, "spacing_active": 0.05})))
    assert r["ok"], r.get("error")
    assert abs(r["results"]["wavelength"] - s.design_wavelength) < 0.2
    z = np.array(r["field"]["z"]); e = np.array(r["field"]["E2"])
    peaks = np.array([z[i] for i in range(1, len(e) - 1) if e[i] >= e[i - 1] and e[i] > e[i + 1]])
    zc, regions = 0.0, []
    for f in s.flatten():
        if f.layer.is_active:
            if regions and zc - regions[-1][1] < 30:
                regions[-1][1] = zc + f.thickness_nm
            else:
                regions.append([zc, zc + f.thickness_nm])
        zc += f.thickness_nm
    assert regions
    for a, b in regions:
        c = (a + b) / 2
        assert abs(peaks[np.argmin(abs(peaks - c))] - c) < 1.0


def test_dbr_design_extra_section_widens_stopband():
    """A second quarter-wave section at a shifted lambda0 widens the stopband; the closed forms are withheld."""
    import json
    from vcsel_sim import api
    base = {"lambda0": 980, "pairs": 20, "first": {"material": "AlGaAs", "x": 0.9}, "second": {"material": "AlGaAs", "x": 0},
            "incident": {"material": "AlGaAs", "x": 0}, "exit": {"material": "AlGaAs", "x": 0}}
    one = json.loads(api.dbr_design(base))
    two = json.loads(api.dbr_design(dict(base, sections=[{"lambda0": 1040, "pairs": 15, "first": base["first"], "second": base["second"]}])))
    assert one["ok"] and two["ok"]
    assert two["stopband"]["width_nm"] > 1.4 * one["stopband"]["width_nm"]
    assert two["R_analytic"] is None and one["R_analytic"] is not None
    assert len(two["groups"]) == 2 and two["groups"][1]["repeats"] == 15
    # the extra section is quarter-wave at its own lambda0
    import numpy as np
    from vcsel_sim import materials
    n = float(np.real(np.atleast_1d(materials.index("AlGaAs", np.array([1040.0]), 0.9, 0))[0]))
    assert abs(two["sections"][0]["d_first"] - 1040 / (4 * n)) < 1e-6


def test_dbr_design_section_grading_options():
    import json
    from vcsel_sim import api
    A, B = {"material": "AlGaAs", "x": 0.9}, {"material": "AlGaAs", "x": 0}
    g1 = {"profile": "linear", "thickness_nm": 20, "steps": 10, "keep_period": True}
    base = {"lambda0": 980, "pairs": 20, "first": A, "second": B, "incident": {"material": "AlGaAs", "x": 0},
            "exit": {"material": "AlGaAs", "x": 0}, "grading": g1}
    sec = {"lambda0": 1040, "pairs": 15, "first": A, "second": B}
    same = json.loads(api.dbr_design(dict(base, sections=[dict(sec, grading="same")])))
    abrupt = json.loads(api.dbr_design(dict(base, sections=[dict(sec, grading=None)])))
    own = json.loads(api.dbr_design(dict(base, sections=[dict(sec, grading=dict(g1, profile="biparabolic", thickness_nm=10))])))
    assert same["groups"][1]["grading"]["profile"] == "linear"
    assert "grading" not in abrupt["groups"][1] or not abrupt["groups"][1]["grading"]
    assert own["groups"][1]["grading"]["profile"] == "biparabolic" and own["groups"][1]["grading"]["thickness_nm"] == 10
    assert same["at_design"]["R"] != abrupt["at_design"]["R"]


def test_dispersion_self_consistency_converges_from_offset_start():
    # strongly dispersive stack (GaN near its gap at 380 nm): the mode with indices evaluated at Re(lambda)
    # must converge from a start 0.3% away (a plain fixed-point loop oscillates with factor ~ -0.8 per pass)
    import json, pathlib
    from vcsel_sim import api
    s = api._structure((pathlib.Path(__file__).parent.parent / "examples" / "gan_380nm_uv_xiamen2026.vcsel.json").read_text())
    m = laser.Model(s)
    ref = laser.analyze(s).wavelength
    lc = laser._mode_at_gain(m, complex(ref * 1.003, 0.01), 0.0)
    again = laser.cold_cavity_mode(m, lc, gain=0.0)            # indices frozen at the returned Re(lambda)
    assert abs(again.real - lc.real) < 1e-9 * ref
