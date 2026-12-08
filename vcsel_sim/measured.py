"""Measured reflectance overlay and longitudinal mode list.

Both are add-ons that only read the existing solver; neither changes any physics model.

* `compare_measured` puts a measured R(lambda) next to the computed one, reports the stopband and the
  cavity dip of each, and (optionally) fits ONE thickness scale factor s applied to every layer of the stack
  (growth-rate calibration). The incident and exit media are semi-infinite and are not scaled. Fit =
  least squares in R over the measured points, coarse grid then golden-section search.
* `longitudinal_modes` lists the cold-cavity resonances inside (and just outside) the stopband and solves the
  exact threshold of each with the same threshold solver as the main analysis. Gain is spectrally flat
  unless the Gain & Current tab supplies a gain spectrum, in which case each mode's threshold is divided by
  the relative gain S(lambda_m) at its wavelength. No carrier-dependent gain spectrum, no index change with
  carrier density (Kramers-Kronig), no spatial hole burning: the list is a screening tool.
"""
from __future__ import annotations

import math

import numpy as np

from . import laser, gain as _gain
from .retarget import walk_layers
from .structure import Structure, Group


# ---------------------------------------------------------------------------
# thickness scale
# ---------------------------------------------------------------------------
def scale_thickness(structure: Structure, s: float) -> Structure:
    """Copy of the design with every stack layer (and every group grading thickness) multiplied by s.
    Thicknesses in waves scale the physical thickness by the same s."""
    out = structure.copy()
    for L, _, _ in walk_layers(out.stack):
        L.thickness = float(L.thickness) * s

    def grades(items):
        for it in items:
            if isinstance(it, Group):
                if it.grading and float(it.grading.get("thickness_nm", 0) or 0) > 0:
                    it.grading = {**it.grading, "thickness_nm": float(it.grading["thickness_nm"]) * s}
                grades(it.children)
    grades(out.stack)
    return out


def _R(structure, lam, part):
    spec = laser.reflectance_spectrum(structure, float(lam.min()), float(lam.max()), part=part, refine=False,
                                      wavelengths=lam)
    return spec["R"]


def _rms(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def features(lam, R, lam0=None, level=0.9, R_band=None, min_depth=0.0):
    """Stopband (band around the peak with R >= level * R_max, default 90 % of the peak, the
    cavity dip inside it bridged) and the cavity dip (deepest minimum inside that band). Works the same on
    measured and computed curves."""
    lam = np.asarray(lam, float)
    R_raw = np.nan_to_num(np.asarray(R, float), nan=0.0)
    R = R_raw if R_band is None else np.nan_to_num(np.asarray(R_band, float), nan=0.0)
    out = {"R_max": None, "lambda_at_max": None, "edge_short": None, "edge_long": None, "center": None,
           "width_nm": None, "dip": None, "R_dip": None, "dip_depth": None, "level": level}
    if len(lam) < 3:
        return out
    i = int(np.argmax(R))
    Rm = float(R[i])
    out.update(R_max=Rm, lambda_at_max=float(lam[i]))
    thr = level * Rm
    above = np.where(R >= thr)[0]
    if not len(above):
        return out
    # the high-R band: all points above the level within 15 % of the peak wavelength form the band; the
    # cavity dip in the middle may split it, so take the outermost above-level points next to the peak
    near = above[np.abs(lam[above] - lam[i]) <= 0.15 * lam[i]]
    # walk outward from the peak while gaps (the cavity dip) stay narrower than 1.5 % of lambda
    idx = np.sort(near)
    k = int(np.searchsorted(idx, i))
    lo_k, hi_k = k, k
    gap = 0.015 * lam[i]
    while lo_k > 0 and lam[idx[lo_k]] - lam[idx[lo_k - 1]] <= gap:
        lo_k -= 1
    while hi_k < len(idx) - 1 and lam[idx[hi_k + 1]] - lam[idx[hi_k]] <= gap:
        hi_k += 1
    a, b = int(idx[lo_k]), int(idx[min(hi_k, len(idx) - 1)])
    while a > 0 and R[a - 1] >= thr:
        a -= 1
    while b < len(R) - 1 and R[b + 1] >= thr:
        b += 1

    def cross(p, q):
        if R[p] == R[q]:
            return float(lam[q])
        return float(lam[p] + (thr - R[p]) * (lam[q] - lam[p]) / (R[q] - R[p]))
    e1 = cross(a - 1, a) if a > 0 else float(lam[a])
    e2 = cross(b + 1, b) if b < len(R) - 1 else float(lam[b])
    out.update(edge_short=e1, edge_long=e2, center=(e1 + e2) / 2, width_nm=e2 - e1)
    # cavity dip: deepest local minimum of the raw curve in the middle 80 % of the band, at least 2 % (and
    # min_depth, the measured noise allowance) below the peak
    Rr = R_raw
    inner = (lam > e1 + 0.1 * (e2 - e1)) & (lam < e2 - 0.1 * (e2 - e1))
    seg = np.where(inner)[0]
    if len(seg) >= 3:
        s1 = seg[1:-1]
        mins = s1[(Rr[s1] <= Rr[s1 - 1]) & (Rr[s1] < Rr[s1 + 1]) & (Rr[s1] < Rm - max(min_depth, 0.02))]
        if len(mins):
            j = int(mins[np.argmin(Rr[mins])])
            lj = float(lam[j])
            x0, x1, x2 = lam[j - 1], lam[j], lam[j + 1]
            y0, y1, y2 = Rr[j - 1], Rr[j], Rr[j + 1]
            den = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if den != 0:
                A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
                B = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / den
                if A > 0 and x0 <= -B / (2 * A) <= x2:
                    lj = float(-B / (2 * A))
            out.update(dip=lj, R_dip=float(Rr[j]), dip_depth=float(Rm - Rr[j]))
    return out


def smooth(R, k=5):
    """Light smoothing for feature finding on measured data (running median then running mean over k points),
    so single noisy points are not taken for the peak or the cavity dip. The plotted and fitted data are raw."""
    R = np.asarray(R, float)
    if len(R) < 3 * k:
        return R
    h = k // 2
    pad = np.pad(R, h, mode="edge")
    med = np.array([np.median(pad[i:i + k]) for i in range(len(R))])
    pad = np.pad(med, h, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _measured_features(lam, R, lam0):
    """Band edges from the lightly smoothed data; the cavity dip from the raw data, counted only when it is
    deeper than 8x the point-to-point noise (rms of raw minus smoothed)."""
    Rs = smooth(R)
    noise = float(np.sqrt(np.mean((R - Rs) ** 2))) if len(R) > 10 else 0.0
    f = features(lam, R, lam0, R_band=Rs, min_depth=8 * noise)
    f["noise_rms"] = noise
    return f


def _dense_features(structure, lam, part):
    """Features of a computed curve on the solver's refined grid (it adds points at the narrow cavity dip,
    which a measured wavelength grid usually steps over)."""
    try:
        sp = laser.reflectance_spectrum(structure, float(lam.min()), float(lam.max()), 2001, part)
        return features(sp["wavelength"], sp["R"], structure.design_wavelength)
    except ValueError:
        return features(lam, _R(structure, lam, part), structure.design_wavelength)


def compare_measured(structure: Structure, lam, R_meas, part="full_top", fit=False, s_min=0.9, s_max=1.1,
                     max_points=1500):
    """Computed R at the measured wavelengths, features of both curves, RMS difference, and optionally the
    best single thickness scale factor s (with its fitted curve)."""
    lam = np.asarray(lam, float)
    R_meas = np.asarray(R_meas, float)
    good = np.isfinite(lam) & np.isfinite(R_meas) & (lam > 0)
    lam, R_meas = lam[good], R_meas[good]
    order = np.argsort(lam)
    lam, R_meas = lam[order], R_meas[order]
    if len(lam) < 5:
        raise ValueError("The measured file needs at least 5 valid (wavelength, R) rows.")
    lam0 = structure.design_wavelength
    # fit on at most max_points evenly picked points (the plotted computed curve uses all of them)
    sel = np.unique(np.linspace(0, len(lam) - 1, min(len(lam), max_points)).round().astype(int))
    lf, Rf = lam[sel], R_meas[sel]
    R_calc = _R(structure, lam, part)
    out = {"wavelength": lam, "R_measured": R_meas, "R_computed": R_calc, "part": part,
           "rms": _rms(R_calc, R_meas),
           "measured": _measured_features(lam, R_meas, lam0), "computed": _dense_features(structure, lam, part)}
    if not fit:
        return out
    if not (0 < s_min < 1 < s_max):
        raise ValueError("The scale range must contain 1 (for example 0.9 to 1.1).")

    def cost(s):
        return _rms(_R(scale_thickness(structure, s), lf, part), Rf)
    grid = np.linspace(s_min, s_max, 81)
    c = np.array([cost(s) for s in grid])
    c = np.where(np.isfinite(c), c, np.inf)
    k = int(np.argmin(c))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = cost(x1), cost(x2)
    for _ in range(40):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = cost(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = cost(x2)
        if b - a < 1e-7:
            break
    s = (a + b) / 2
    fitted = scale_thickness(structure, s)
    R_fit = _R(fitted, lam, part)
    out.update(scale=float(s), rms_fit=_rms(R_fit, R_meas), R_fitted=R_fit,
               fitted=_dense_features(fitted, lam, part),
               at_edge=bool(k == 0 or k == len(grid) - 1),
               scan={"s": grid, "rms": np.where(np.isfinite(c), c, np.nan)},
               design_fitted=fitted.to_dict())
    return out


# ---------------------------------------------------------------------------
# longitudinal modes
# ---------------------------------------------------------------------------
def _resonances(model, lo, hi, points, max_refine=10):
    """Cold-cavity resonances in [lo, hi]: local minima of |A0/B0| refined by the complex Newton."""
    from . import tmm
    lam = np.linspace(lo, hi, points)
    ns = model.indices(lam, 0.0)
    one = np.ones_like(lam, dtype=complex)
    E0, H0 = tmm.fields_up(ns, list(model.d), lam, (one, ns[-1] * one), model.sig, model.rmodel)[0]
    A0, B0 = tmm.amplitudes(E0, H0, ns[0])
    m = np.abs(A0 / B0)
    idx = np.where((m[1:-1] < m[:-2]) & (m[1:-1] < m[2:]))[0] + 1
    # refine only the deepest minima (a Fabry-Perot resonance is a deep dip of |A0/B0|; shallow ripples are not)
    if len(idx) > max_refine:
        idx = np.sort(idx[np.argsort(m[idx])[:max_refine]])
    found = []
    for i in idx:
        try:
            lc = laser._mode_at_gain(model, laser.cold_cavity_mode(model, lam[i]), 0.0)
        except (FloatingPointError, ZeroDivisionError, ValueError):
            continue
        if not np.isfinite(lc.real) or lc.imag <= 0 or not (lo <= lc.real <= hi):
            continue
        if any(abs(lc.real - f.real) < 1e-6 * lc.real for f in found):
            continue
        found.append(lc)
    return sorted(found, key=lambda z: z.real)


G_ESTIMATE_ONLY = 2e4      # cm^-1: above this the cold-cavity estimate is reported instead of an exact solve


def mirror_stopband(structure: Structure, threshold=0.99):
    """Band where BOTH mirrors (seen from the cavity) have R >= threshold: the intersection of the top-DBR and
    bottom-DBR stopbands, with the same 99 % convention as the DBR Design tab. None when it cannot be found."""
    lam0 = structure.design_wavelength
    bands = []
    for part in ("top_dbr", "bottom_dbr"):
        try:
            sp = laser.reflectance_spectrum(structure, 0.6 * lam0, 1.4 * lam0, 4001, part, refine=False)
        except ValueError:
            continue
        st = laser.stopband(sp, threshold, lam0)
        if st.get("edge_short") is None:
            return None
        bands.append((st["edge_short"], st["edge_long"]))
    if not bands:
        return None
    lo, hi = max(b[0] for b in bands), min(b[1] for b in bands)
    return (lo, hi) if hi > lo else None


def longitudinal_modes(structure: Structure, analysis=None, points=6001):
    """Longitudinal (Fabry-Perot) modes of the design: every cold-cavity resonance inside the mirror stopband
    (both mirrors R >= 99 %) plus the nearest one on each side outside it. Each mode gets its own threshold
    material gain from the same exact solver as the main analysis (flat gain, same structure); the mode of
    the main analysis is flagged `main`."""
    model = laser.Model(structure)
    if not model.active.any():
        raise ValueError("The structure has no active layers, so there is no threshold to compare.")
    lam0 = structure.design_wavelength
    lam_main = analysis["wavelength"] if analysis else None
    ref = lam_main if lam_main is not None else lam0
    with np.errstate(all="ignore"):
        sb = mirror_stopband(structure)
    w = (sb[1] - sb[0]) if sb else 0.1 * lam0
    res = []
    for widen in (0.6, 1.5):
        c = (sb[0] + sb[1]) / 2 if sb else ref
        lo, hi = max(c - (0.5 + widen) * w, 0.5 * lam0), min(c + (0.5 + widen) * w, 1.5 * lam0)
        with np.errstate(all="ignore"):
            res = _resonances(model, lo, hi, points)
        if any(z.real < ref * (1 - 1e-4) for z in res) and any(z.real > ref * (1 + 1e-4) for z in res):
            break
    if lam_main is not None and not any(abs(z.real - lam_main) < 1e-4 * lam_main for z in res):
        res.append(laser.cold_cavity_mode(model, lam_main))
        res.sort(key=lambda z: z.real)
    inside = [z for z in res if sb and sb[0] <= z.real <= sb[1]]
    below = [z for z in res if z.real < ref * (1 - 1e-4) and z not in inside]
    above = [z for z in res if z.real > ref * (1 + 1e-4) and z not in inside]
    keep = inside + ([max(below, key=lambda z: z.real)] if below else []) + \
        ([min(above, key=lambda z: z.real)] if above else [])
    if not sb:                                    # no stopband found: the main mode and its two neighbours
        keep = [z for z in res if abs(z.real - ref) < 1e-4 * ref] + keep
    seen, uniq = set(), []
    for z in sorted(keep, key=lambda z: z.real):
        k = round(z.real, 6)
        if k not in seen:
            seen.add(k)
            uniq.append(z)
    res = uniq

    # gain spectrum from the Gain & Current tab (relative gain S at each wavelength), if one is set
    am = structure.active_region or {}
    S_of = _gain_shape(am, structure.temperature)

    modes = []
    for z in res:
        m = {"lambda_cold": float(z.real), "q_cold": float(z.real / (2 * z.imag)) if z.imag > 0 else None,
             "in_stopband": bool(sb and sb[0] <= z.real <= sb[1])}
        # modes far outside the stopband need material gains no quantum well can give; the exact solver does
        # not converge there, so they get the cold-cavity estimate g ~ alpha_total / Gamma instead
        with np.errstate(all="ignore"):
            g_est = float(laser._gain_guess(model, z))
        if not m["in_stopband"] and g_est > G_ESTIMATE_ONLY:
            m.update(wavelength=float(z.real), g_th=None, g_th_estimate=g_est)
            modes.append(m)
            continue
        try:
            with np.errstate(all="ignore"):
                a = laser.analyze(structure, lam_guess=float(z.real)).summary()
            m.update(wavelength=float(a["wavelength"]), g_th=float(a["threshold_gain"]),
                     converged=bool(a["converged"]), gamma=a.get("confinement"),
                     enhancement=a.get("enhancement"), alpha_i=a.get("alpha_i"), alpha_m=a.get("alpha_m"),
                     modal_gain=a.get("modal_gain"))
            if not a["converged"]:
                m.update(g_th=None, g_th_estimate=g_est, gamma=None, alpha_i=None, alpha_m=None, modal_gain=None)
            elif abs(m["wavelength"] - z.real) > 0.02 * z.real:
                m["note"] = "solver moved to another mode"
        except Exception as e:
            m.update(wavelength=float(z.real), g_th=None, error=str(e))
        g = m.get("g_th") or m.get("g_th_estimate")
        if S_of is not None and g:
            S = float(S_of(m["wavelength"]))
            m["S"] = S
            m["g_peak_needed"] = g / S if S > 1e-3 else None      # peak gain the wells must reach for this mode
        modes.append(m)
    # main mode, spacing, relative thresholds
    ref_l = lam_main if lam_main is not None else lam0
    km = int(np.argmin([abs(m["wavelength"] - ref_l) for m in modes])) if modes else -1
    key = "g_peak_needed" if S_of is not None else None

    def need(m):
        return m.get(key) if key else (m.get("g_th") or m.get("g_th_estimate"))
    for k, m in enumerate(modes):
        m["main"] = k == km
        # spacing between the passive (cold-cavity) resonances: a property of the cavity alone
        m["d_short"] = m["lambda_cold"] - modes[k - 1]["lambda_cold"] if k > 0 else None
        m["d_long"] = modes[k + 1]["lambda_cold"] - m["lambda_cold"] if k < len(modes) - 1 else None
        if km >= 0 and need(m) and need(modes[km]):
            m["ratio"] = need(m) / need(modes[km])
            m["ratio_is_estimate"] = m.get("g_th") is None
    out = {"modes": modes, "stopband": list(sb) if sb else None, "gain_spectrum": S_of is not None,
           "main_index": km, "estimate_above": G_ESTIMATE_ONLY}
    if km >= 0:
        main = modes[km]
        nb = [d for d in (main.get("d_short"), main.get("d_long")) if d]
        out["spacing_nm"] = min(nb) if nb else None
        cand = [(need(m), k) for k, m in enumerate(modes) if need(m)]
        if cand:
            out["lowest_threshold"] = min(cand)[1]
        r = [(m["ratio"], m["ratio_is_estimate"]) for k, m in enumerate(modes) if k != km and m.get("ratio")]
        if r:
            out["next_ratio"], out["next_ratio_is_estimate"] = min(r)
        out["n_in_stopband"] = sum(1 for m in modes if m["in_stopband"])
    return out


def _gain_shape(am, temperature=None):
    """Relative gain S(lambda) (1 at the gain peak) from the Gain & Current settings, or None when no gain
    spectrum is set. Uses the same function as the threshold-current calculation."""
    if not am or not am.get("enabled"):
        return None
    sp = am.get("spectrum") or {}
    if sp.get("mode", "off") in ("off", None, ""):
        return None

    def S(lam):
        try:
            return _gain.spectral_factor(sp, lam, temperature)[0]
        except ValueError:
            return 0.0              # outside a measured spectrum, or beyond the shape's zero
    return S
