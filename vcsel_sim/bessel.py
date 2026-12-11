"""Bessel functions J_n(x) and K_n(x) of integer order, numpy only (the browser engine has no scipy).

Both use integral representations whose trapezoidal sums converge exponentially fast:

  J_n(x) = (1/2pi) * integral_0^2pi cos(n t - x sin t) dt          (Bessel's integral; periodic integrand)
  K_n(x) = integral_0^inf exp(-x cosh t) cosh(n t) dt               (x > 0; even, double-exponential decay)

(Abramowitz & Stegun 9.1.21 and 9.6.24; DLMF 10.9.2 and 10.32.9.) The trapezoidal rule is spectrally accurate
for a periodic analytic integrand and for an analytic integrand decaying on the whole real line (Trefethen &
Weideman, SIAM Rev. 56, 385 (2014)), so a modest number of nodes gives ~1e-15 relative accuracy. K is returned
scaled, Ks_n(x) = exp(x) K_n(x), so that large arguments do not underflow.
Checked against tabulated values in tests/test_aperture.py.
"""
from __future__ import annotations

import numpy as np


def jn(n, x):
    """J_n(x) for integer n (any sign) and real x (scalar or array)."""
    n = int(n)
    x = np.asarray(x, dtype=float)
    if n < 0:
        return (-1) ** (-n) * jn(-n, x)
    xm = float(np.max(np.abs(x))) if x.size else 0.0
    M = int(2 * (xm + n)) + 48          # nodes: well beyond the integrand's bandwidth (|n| + |x|)
    t = 2 * np.pi * np.arange(M) / M
    val = np.cos(n * t[:, None] - np.ravel(x)[None, :] * np.sin(t)[:, None]).mean(axis=0)
    return val.reshape(x.shape) if x.shape else float(val[0])


def kn_scaled(n, x):
    """exp(x) K_n(x) for integer n and real x > 0 (scalar or array)."""
    n = abs(int(n))
    x = np.asarray(x, dtype=float)
    xs = np.ravel(x)
    if np.any(xs <= 0):
        raise ValueError("K_n(x) needs x > 0")
    h = 0.15                            # trapezoid error ~exp(-pi^2 / h): far below 1e-16
    # integrand exp(-x (cosh t - 1)) cosh(n t): stop where it has fallen below ~1e-17 of its peak
    xmin = float(xs.min())
    T = 1.0
    for _ in range(60):
        if xmin * (np.cosh(T) - 1) - n * T > 40 + n * np.log(max(n, 1)):
            break
        T += 0.5
    t = np.arange(0.0, T + h, h)
    w = np.full(t.shape, h)
    w[0] = h / 2
    # in log form so that neither cosh overflows: log cosh(nt) = nt + log1p(exp(-2nt)) - log 2,
    # cosh t - 1 = 2 sinh^2(t/2)
    lch = n * t + np.log1p(np.exp(-2 * n * t)) - np.log(2.0)
    c1 = 2 * np.sinh(np.minimum(t, 1400.0) / 2) ** 2
    val = (np.exp(np.minimum(-xs[None, :] * c1[:, None] + lch[:, None], 700.0)) * w[:, None]).sum(axis=0)
    return val.reshape(x.shape) if x.shape else float(val[0])


def kn(n, x):
    """K_n(x) (unscaled)."""
    return np.exp(-np.asarray(x, dtype=float)) * kn_scaled(n, x)
