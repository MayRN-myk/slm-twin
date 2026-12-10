"""Fitting device parameters to measurements, with standard errors.

Two small physical models do most of the calibration:

* Grey-level response: uniform grey fields of level g transmit
      P(g) = scale * (leakage + (1 - leakage) * (g / g_max) ** gamma)
* Fill factor: a uniformly lit pixel grid diffracts into pixel orders m with
      P_m / P_0 = sinc^2(m * fill)        (np.sinc(x) = sin(pi x) / (pi x))
  because the clear window of width fill * pitch is Fourier transformed at
  the pixel-order frequencies m / pitch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares


@dataclass
class FitResult:
    params: dict
    stderr: dict
    residuals: np.ndarray
    success: bool
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return ", ".join(f"{k} = {v:.4g} +- {self.stderr[k]:.2g}" for k, v in self.params.items())


def fit(model, x, y, p0, names, bounds=(-np.inf, np.inf), sigma=None):
    """Weighted nonlinear least squares with covariance from the Jacobian.

    Without `sigma`, the covariance is scaled by the reduced chi-square, i.e.
    the scatter of the residuals sets the error bars.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = 1.0 if sigma is None else 1.0 / np.asarray(sigma, float)
    res = least_squares(lambda p: (model(x, *p) - y) * w, p0, bounds=bounds)
    J = res.jac
    dof = max(1, len(y) - len(p0))
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((len(p0), len(p0)), np.nan)
    if sigma is None:
        cov = cov * (res.fun @ res.fun) / dof
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    return FitResult(dict(zip(names, res.x, strict=True)), dict(zip(names, err, strict=True)),
                     res.fun / w, bool(res.success), {"cov": cov, "dof": dof})


def grey_response(g, gamma, leakage, scale, levels=256):
    return scale * (leakage + (1 - leakage) * (np.asarray(g, float) / (levels - 1)) ** gamma)


def fit_grey_response(grey, power, levels=256, sigma=None):
    """Fit gamma, leakage (1/contrast) and an overall scale to grey-level powers."""
    model = lambda g, gamma, leak, scale: grey_response(g, gamma, leak, scale, levels)
    p0 = (2.0, max(1e-4, float(np.min(power) / np.max(power))), float(np.max(power)))
    return fit(model, grey, power, p0, ("gamma", "leakage", "scale"),
               bounds=([0.2, 0.0, 0.0], [6.0, 0.5, np.inf]), sigma=sigma)


def replica_ratio(m, fill):
    return np.sinc(np.asarray(m, float) * fill) ** 2


def fit_fill_factor(orders, ratios, sigma=None):
    """Fit the 1D fill factor from pixel-order power ratios P_m / P_0 (m != 0)."""
    return fit(replica_ratio, orders, ratios, (0.8,), ("fill",), bounds=([0.05], [1.0]),
               sigma=sigma)


def monte_carlo(func, nominal: dict, sigma: dict, n=1000, seed=0):
    """Propagate Gaussian input uncertainties through func(**params) by sampling.

    Returns (mean, std, samples) of func's output.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = {k: v + rng.normal(0, sigma.get(k, 0.0)) for k, v in nominal.items()}
        out.append(func(**p))
    out = np.asarray(out, float)
    return out.mean(axis=0), out.std(axis=0, ddof=1), out
