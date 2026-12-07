"""Interface roughness (optional): rough-interface [E,H] jump, sigma assignment, scattering in the budget.

Checks:
  R1  sigma = 0 (or roughness off) gives exactly the smooth-interface results
  R2  single rough interface: R = R0 exp(-4 k1^2 s^2) (Debye-Waller) / R0 exp(-4 k1 k2 s^2) (Nevot-Croce);
      Debye-Waller loss = 4 k0^2 s^2 n1 (n1-n2)^2/(n1+n2) to second order; Nevot-Croce loss is O(s^4)
  R3  passivity: a rough stack never creates power (R + T <= 1 from both sides, Debye-Waller)
  R4  slab laser with rough facets: energy balance rt_gain = rt_loss + rt_transmission and tau = n/(c g_th)
      still hold once the scattered power is counted
  R5  sigma assignment: uniform, growing, group and layer overrides
"""
import json
from pathlib import Path

import numpy as np

from vcsel_sim import laser, tmm
from vcsel_sim.structure import Group, Layer, Structure

C_NM_PS = 2.99792458e5
ROOT = Path(__file__).resolve().parents[1]


def fixed(name, n, d_nm, typ="undoped", alpha=0.0):
    return Layer(name=name, material="Generic", index_mode="fixed", n_real=n, thickness=d_nm,
                 thickness_unit="nm", layer_type=typ, absorption=alpha)


def test_R1_zero_sigma_is_smooth():
    s = Structure.from_dict(json.loads((ROOT / "examples" / "gaas_980nm_vcsel.vcsel.json").read_text()))
    a0 = laser.analyze(s)
    for r in ({"enabled": True, "sigma_nm": 0.0}, {"enabled": False, "sigma_nm": 3.0}):
        s.roughness = r
        a = laser.analyze(s)
        assert a.threshold_gain == a0.threshold_gain and a.wavelength == a0.wavelength
        assert a.rt_scatter == 0.0 and a.lifetime_ps == a0.lifetime_ps
    # interface_jump is the identity at sigma = 0 and close to it for tiny sigma
    lam = np.array([980.0])
    assert tmm.interface_jump(3.5, 2.9, lam, 0.0) is None
    J = tmm.interface_jump(3.5 + 0j, 2.9 + 0j, lam, 1e-6)
    assert max(abs(J[0][0] - 1), abs(J[1][0]), abs(J[2][0]), abs(J[3][0] - 1)) < 1e-12


def test_R2_single_interface():
    lam = np.array([980.0])
    k0 = 2 * np.pi / 980.0
    for n1, n2 in ((1.0, 3.5), (3.5, 2.9), (2.9, 3.5)):
        R0 = ((n1 - n2) / (n1 + n2)) ** 2
        for sg in (0.5, 2.0, 5.0):
            nl = [np.array([n1 + 0j]), np.array([n2 + 0j])]
            _, _, R, T = tmm.reflection_from_top(nl, [], lam, [sg], "debye_waller")
            assert abs(R[0] - R0 * np.exp(-4 * (k0 * n1) ** 2 * sg ** 2)) < 1e-14
            loss2 = 4 * k0 ** 2 * sg ** 2 * n1 * (n1 - n2) ** 2 / (n1 + n2)
            assert abs((1 - R[0] - T[0]) - loss2) < 2 * loss2 ** 2 + 1e-14 or abs((1 - R[0] - T[0]) / loss2 - 1) < 0.05
            _, _, R, T = tmm.reflection_from_top(nl, [], lam, [sg], "nevot_croce")
            assert abs(R[0] - R0 * np.exp(-4 * k0 ** 2 * n1 * n2 * sg ** 2)) < 1e-14
            assert abs(1 - R[0] - T[0]) < 0.05 * loss2          # fourth order only: far below the Debye-Waller loss
    # from the other side: reflection uses that side's k
    nl = [np.array([1.0 + 0j]), np.array([3.5 + 0j])]
    _, _, R, _ = tmm.reflection_from_bottom(nl, [], lam, [2.0], "debye_waller")
    assert abs(R[0] - (2.5 / 4.5) ** 2 * np.exp(-4 * (k0 * 3.5) ** 2 * 4.0)) < 1e-14


def test_R3_passive():
    rng = np.random.default_rng(3)
    lam = np.linspace(900, 1100, 201)
    for _ in range(5):
        L = 12
        n = [1.0 + 0j] + list(rng.uniform(1.4, 3.6, L) + 0j) + [3.5 + 0j]
        d = list(rng.uniform(20, 200, L))
        sg = list(rng.uniform(0, 4, L + 1))
        for f in (tmm.reflection_from_top, tmm.reflection_from_bottom):
            _, _, R, T = f(n, d, lam, sg, "debye_waller")
            assert np.all(R + T <= 1 + 1e-12)
            _, _, R0, T0 = f(n, d, lam)
            assert np.max(np.abs(R0 + T0 - 1)) < 1e-12


def test_R4_slab_laser_balance_and_lifetime():
    n, lam0, m = 3.5, 980.0, 20
    Lc = m * lam0 / (2 * n)
    for model in ("debye_waller", "nevot_croce"):
        s = Structure(name="slab", design_wavelength=lam0, top=fixed("air", 1.0, 0, "other"),
                      substrate=fixed("out", 1.0, 0, "other"), stack=[fixed("gain", n, Lc, "active")],
                      roughness={"enabled": True, "model": model, "sigma_nm": 5.0})
        a = laser.analyze(s)
        assert a.converged
        bal = abs(a.rt_gain - a.rt_loss - a.rt_transmission) / a.rt_gain
        tau_an = n / (C_NM_PS * a.threshold_gain * 1e-7)
        assert bal < 1e-10 and abs(a.lifetime_ps - tau_an) / tau_an < 1e-9
        if model == "debye_waller":
            assert a.rt_scatter > 0 and a.alpha_scatter > 0
            assert len(a.scatter_interfaces) == 2
        else:
            assert abs(a.rt_scatter) < 1e-3 * a.rt_transmission


def test_R5_sigma_assignment():
    top = Group(name="T", repeats=2, children=[fixed("H", 3.5, 70), fixed("L", 2.9, 84.5)], role="top_dbr",
                roughness_nm=2.0)
    cav = fixed("cav", 3.5, 280, "active")
    cav.roughness_nm = 0.5
    bot = Group(name="B", repeats=1, children=[fixed("L", 2.9, 84.5), fixed("H", 3.5, 70)], role="bottom_dbr")
    s = Structure(design_wavelength=980.0, top=fixed("air", 1.0, 0, "other"),
                  substrate=fixed("sub", 3.5, 0, "other"), stack=[top, cav, bot],
                  roughness={"enabled": True, "sigma_nm": 1.0, "profile": "uniform"})
    m = laser.Model(s)
    assert m.sig == [2.0, 2.0, 2.0, 2.0, 0.5, 1.0, 1.0, 1.0]
    s.roughness["profile"] = "growing"
    m = laser.Model(s)
    tot = m.total_thickness
    assert m.sig[:5] == [2.0, 2.0, 2.0, 2.0, 0.5]
    assert abs(m.sig[5] - (84.5 + 70) / tot) < 1e-12 and abs(m.sig[6] - 70 / tot) < 1e-12 and m.sig[7] == 0.0
    # round trip through the file format
    s2 = Structure.from_dict(json.loads(json.dumps(s.to_dict())))
    assert laser.Model(s2).sig == m.sig
    # files without roughness stay unchanged
    d = Structure(stack=[fixed("x", 3.5, 10)]).to_dict()
    assert "roughness" not in d and "roughness_nm" not in d["stack"][0]


def test_R6_nevot_croce_matches_parratt_recursion():
    """Independent check against the standard Parratt recursion with Nevot-Croce factors (the form used in
    X-ray/neutron reflectometry): the two differ only at fourth order in sigma (the Parratt form keeps
    t12 t21 - r12 r21 = 1; ours keeps Nevot-Croce's transmission factor), so R agrees to < 2e-6 at 1 nm."""
    def parratt(n, d, lam, sg):
        k = [2 * np.pi * ni / lam for ni in n]
        X = 0 * lam
        for j in range(len(n) - 2, -1, -1):
            r = (k[j] - k[j + 1]) / (k[j] + k[j + 1]) * np.exp(-2 * k[j] * k[j + 1] * sg[j] ** 2)
            ph = np.exp(2j * k[j + 1] * d[j]) if j < len(d) else 1.0
            X = (r + X * ph) / (1 + r * X * ph)
        return np.abs(X) ** 2
    rng = np.random.default_rng(1)
    lam = np.linspace(900, 1100, 401)
    for _ in range(5):
        L = 20
        n = [1.0] + list(rng.uniform(1.4, 3.6, L)) + [3.5]
        d = list(rng.uniform(20, 200, L))
        sg = [1.0] * (L + 1)
        _, _, R, _ = tmm.reflection_from_top([x + 0j for x in n], d, lam, sg, "nevot_croce")
        assert np.max(np.abs(R - parratt(n, d, lam, sg))) < 2e-6
        # and the smooth limit is the same recursion exactly
        _, _, R0, _ = tmm.reflection_from_top([x + 0j for x in n], d, lam)
        assert np.max(np.abs(R0 - parratt(n, d, lam, [0.0] * (L + 1)))) < 1e-12


def test_R7_debye_waller_loss_is_scalar_total_integrated_scatter():
    """Scalar scattering theory (Bennett & Porteus, JOSA 51, 123 (1961); Carniglia, Opt. Eng. 18, 104 (1979)):
    a rough interface scatters TIS_R = R0 (4 pi n1 s / lambda)^2 of the light in reflection and
    TIS_T = T0 (2 pi (n1 - n2) s / lambda)^2 in transmission. The Debye-Waller jump loses exactly their sum
    to second order in s."""
    lam = np.array([980.0])
    k0 = 2 * np.pi / 980.0
    for n1, n2 in ((1.0, 3.5), (3.5, 2.9), (2.9, 3.5), (3.52, 1.46)):
        R0 = ((n1 - n2) / (n1 + n2)) ** 2
        T0 = 1 - R0
        for sg in (0.2, 0.5, 1.0):
            tis = R0 * (2 * k0 * n1 * sg) ** 2 + T0 * (k0 * (n1 - n2) * sg) ** 2
            _, _, R, T = tmm.reflection_from_top([np.array([n1 + 0j]), np.array([n2 + 0j])], [], lam, [sg], "debye_waller")
            assert abs((1 - R[0] - T[0]) / tis - 1) < 0.02 * (sg / 0.2) ** 2
