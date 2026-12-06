"""Transfer-matrix core (normal incidence, 1D).

Conventions
-----------
* Layers are ordered top -> bottom: index 0 is the semi-infinite exit (top)
  medium, the last entry is the semi-infinite substrate.
* z is measured DOWNWARD from the top surface (z=0 at the top of the first
  stack layer). The "forward" (+z) wave travels down toward the substrate.
* Time dependence exp(-i w t); complex index n = n' + i k with k > 0 = loss.
* In each layer E(z) = A exp(ik(z-z_top)) + B exp(-ik(z-z_top)) and the
  normalized magnetic field H = n (A e^{..} - B e^{..}) (units of the free-space
  admittance). [E, H] is continuous at every interface.
* Characteristic matrix of a layer (thickness d, phase delta = 2 pi n d / lambda):
      [E;H](z+d) = [[cos d, i sin d / n], [i n sin d, cos d]] [E;H](z)

All functions are vectorized over wavelength (1D numpy array).
"""
from __future__ import annotations

import numpy as np


def _expint(c, d):
    """Integral_0^d exp(c u) du for complex c (vectorized, stable for c->0)."""
    c = np.asarray(c, dtype=complex)
    small = np.abs(c * d) < 1e-8
    safe = np.where(small, 1.0, c)
    val = np.expm1(np.where(small, 0.0, c * d)) / safe   # never evaluate exp of a discarded branch
    return np.where(small, d * (1 + c * d / 2), val)


ROUGHNESS_MODELS = ("debye_waller", "nevot_croce")


def interface_jump(n_above, n_below, lam, sigma, model="debye_waller"):
    """[E,H] jump across a rough interface (normal incidence, RMS roughness sigma in nm):
    [E;H]_above = J [E;H]_below. Returns (j11, j12, j21, j22), or None for sigma <= 0 (smooth: J = identity).

    The rough interface is a smooth one whose Fresnel coefficients are multiplied by roughness factors
    (k = 2 pi Re(n) / lambda on each side; the reflection from side 1 uses k1, from side 2 uses k2):
      debye_waller : r12' = r12 exp(-2 k1^2 s^2), r21' = r21 exp(-2 k2^2 s^2), t' = t exp(-(k1-k2)^2 s^2 / 2)
                     (scalar Kirchhoff / Debye-Waller form: the coherent field lost is taken as scattered out of
                     the mode, so it is the UPPER bound on the scattering loss)
      nevot_croce  : r' = r exp(-2 k1 k2 s^2),  t' = t exp(+(k1-k2)^2 s^2 / 2)
                     (graded-interface limit, correlation length << wavelength: conserves power to second
                     order in s, i.e. ~no loss, only a slightly weaker reflection)
    In amplitudes (A down, B up) [A1;B1] = M [A2;B2] with M = (1/t12)[[1, -r21], [r12, t12 t21 - r12 r21]],
    and J = P1 M P2^-1 with P = [[1, 1], [n, -n]]. For sigma = 0 this is exactly the identity."""
    if not sigma or sigma <= 0:
        return None
    if model not in ROUGHNESS_MODELS:
        raise ValueError(f"unknown roughness model '{model}'")
    n1 = np.asarray(n_above, dtype=complex) * np.ones_like(lam, dtype=complex)
    n2 = np.asarray(n_below, dtype=complex) * np.ones_like(lam, dtype=complex)
    k1 = 2 * np.pi * np.real(n1) / lam
    k2 = 2 * np.pi * np.real(n2) / lam
    s2 = float(sigma) ** 2
    r12 = (n1 - n2) / (n1 + n2)
    r21 = -r12
    t12 = 2 * n1 / (n1 + n2)
    t21 = 2 * n2 / (n1 + n2)
    if model == "debye_waller":
        r12 = r12 * np.exp(-2 * k1 ** 2 * s2)
        r21 = r21 * np.exp(-2 * k2 ** 2 * s2)
        ft = np.exp(-0.5 * (k1 - k2) ** 2 * s2)
    else:
        f = np.exp(-2 * k1 * k2 * s2)
        r12, r21 = r12 * f, r21 * f
        ft = np.exp(0.5 * (k1 - k2) ** 2 * s2)
    t12, t21 = t12 * ft, t21 * ft
    m11, m12, m21, m22 = 1 / t12, -r21 / t12, r12 / t12, (t12 * t21 - r12 * r21) / t12
    # P2^-1 = 0.5 [[1, 1/n2], [1, -1/n2]];  M P2^-1:
    q11, q12 = 0.5 * (m11 + m12), 0.5 * (m11 - m12) / n2
    q21, q22 = 0.5 * (m21 + m22), 0.5 * (m21 - m22) / n2
    # P1 (M P2^-1)
    return (q11 + q21, q12 + q22, n1 * (q11 - q21), n1 * (q12 - q22))


def _jump(EH, J, inverse=False):
    if J is None:
        return EH
    E, H = EH
    j11, j12, j21, j22 = J
    if inverse:
        det = j11 * j22 - j12 * j21
        j11, j12, j21, j22 = j22 / det, -j12 / det, -j21 / det, j11 / det
    return j11 * E + j12 * H, j21 * E + j22 * H


def _interface(n_list, lam, sig, i, rmodel):
    """Jump matrix of interface i (between n_list[i] above and n_list[i+1] below), None if smooth."""
    if sig is None:
        return None
    return interface_jump(n_list[i], n_list[i + 1], lam, sig[i], rmodel)


def fields_up(n_list, d_list, lam, start, sig=None, rmodel="debye_waller"):
    """Propagate [E,H] from the top of the substrate up to the top surface.

    n_list : list of complex arrays (len L+2) incl. top medium [0] and substrate [-1]
    d_list : thicknesses (nm) of the L inner layers (len L)
    start  : (E, H) at the substrate interface, substrate side (arrays)
    sig    : optional RMS roughness (nm) of each interface (len L+1; interface i lies between n_list[i] and
             n_list[i+1]); None = all interfaces smooth ([E,H] continuous)
    Returns list tops[j]: (E,H) at the top of medium j, on medium j's side (j = 1..L layers, L+1 substrate),
    and tops[0] = (E,H) at z=0 on the top-medium side (equal to tops[1] when the surface is smooth).
    """
    E, H = start
    L = len(d_list)
    tops = [None] * (L + 2)
    tops[L + 1] = (E, H)  # top of substrate
    for j in range(L, 0, -1):
        E, H = _jump((E, H), _interface(n_list, lam, sig, j, rmodel))
        n = n_list[j]
        delta = 2 * np.pi * n * d_list[j - 1] / lam
        c, s = np.cos(delta), np.sin(delta)
        # propagate upward by d: inverse matrix (delta -> -delta)
        E, H = c * E - 1j * s / n * H, -1j * n * s * E + c * H
        tops[j] = (E, H)
    tops[0] = _jump((E, H), _interface(n_list, lam, sig, 0, rmodel))
    return tops


def fields_down(n_list, d_list, lam, start, sig=None, rmodel="debye_waller"):
    """Propagate [E,H] from the top surface (z=0, top-medium side) down to the substrate.
    Returns list of (E,H) at the TOP of each medium on its own side (index 0 = top medium, 1..L layers,
    L+1 substrate). sig: optional interface roughness, as in fields_up."""
    E, H = start
    L = len(d_list)
    tops = [None] * (L + 2)
    tops[0] = (E, H)
    for j in range(1, L + 1):
        E, H = _jump((E, H), _interface(n_list, lam, sig, j - 1, rmodel), inverse=True)
        tops[j] = (E, H)
        n = n_list[j]
        delta = 2 * np.pi * n * d_list[j - 1] / lam
        c, s = np.cos(delta), np.sin(delta)
        E, H = c * E + 1j * s / n * H, 1j * n * s * E + c * H
    tops[L + 1] = _jump((E, H), _interface(n_list, lam, sig, L, rmodel), inverse=True)
    return tops


def amplitudes(E, H, n):
    """Forward (down-going, A) and backward (up-going, B) amplitudes from E,H."""
    return 0.5 * (E + H / n), 0.5 * (E - H / n)


def characteristic_matrix(n_list, d_list, lam):
    """Total characteristic matrix M of the inner layers such that
    [E;H](bottom) = M [E;H](top). Returns (m11, m12, m21, m22)."""
    m11 = np.ones_like(lam, dtype=complex); m12 = np.zeros_like(m11)
    m21 = np.zeros_like(m11); m22 = np.ones_like(m11)
    for j in range(1, len(d_list) + 1):
        n = n_list[j]
        delta = 2 * np.pi * n * d_list[j - 1] / lam
        c, s = np.cos(delta), np.sin(delta)
        p11, p12, p21, p22 = c, 1j * s / n, 1j * n * s, c
        m11, m12, m21, m22 = (p11 * m11 + p12 * m21, p11 * m12 + p12 * m22,
                              p21 * m11 + p22 * m21, p21 * m12 + p22 * m22)
    return m11, m12, m21, m22


def reflection_from_top(n_list, d_list, lam, sig=None, rmodel="debye_waller"):
    """Amplitude reflection & transmission for light incident from the top medium.
    Returns r, t (field), R, T (power). sig: optional interface roughness (see fields_up)."""
    n0, ns = n_list[0], n_list[-1]
    # outgoing-only in substrate: A_s = 1, B_s = 0 -> E=1, H=ns
    tops = fields_up(n_list, d_list, lam, (np.ones_like(lam, dtype=complex), ns * np.ones_like(lam, dtype=complex)),
                     sig, rmodel)
    E0, H0 = tops[0]
    A0, B0 = amplitudes(E0, H0, n0)
    r = B0 / A0
    t = 1.0 / A0
    R = np.abs(r) ** 2
    T = np.real(ns) / np.real(n0) * np.abs(t) ** 2
    return r, t, R, T


def reflection_from_bottom(n_list, d_list, lam, sig=None, rmodel="debye_waller"):
    """Reflection for light incident from the substrate going up."""
    return reflection_from_top(list(n_list[::-1]), list(d_list[::-1]), lam,
                               None if sig is None else list(sig[::-1]), rmodel)


def layer_intensity_integral(A, B, n, d, lam):
    """Integral over a layer of |E|^2 dz (exact, analytic) for E = A e^{iku} + B e^{-iku}."""
    k = 2 * np.pi * n / lam
    kr, ki = np.real(k), np.imag(k)
    return (np.abs(A) ** 2 * np.real(_expint(-2 * ki, d)) + np.abs(B) ** 2 * np.real(_expint(2 * ki, d))
            + 2 * np.real(A * np.conj(B) * _expint(2j * kr, d)))
