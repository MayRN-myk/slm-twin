"""Measurements on far-field patterns, used identically on simulated and camera images.

Every function takes an intensity image I with a coordinate vector u [m]
shared by both axes (u[j] is the position of column j and of row j).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit


def _index(u, value):
    """Fractional array index of physical position `value` on axis u."""
    return (value - u[0]) / (u[1] - u[0])


def peak_position(I, u, guess, half_width):
    """Intensity-weighted centroid (x, y) [m] of the peak near `guess` = (x, y)."""
    du = u[1] - u[0]
    ix, iy = int(round(_index(u, guess[0]))), int(round(_index(u, guess[1])))
    h = max(1, int(round(half_width / du)))
    sl = (slice(max(iy - h, 0), iy + h + 1), slice(max(ix - h, 0), ix + h + 1))
    patch = I[sl]
    patch = patch - patch.min()
    ys, xs = np.mgrid[sl]
    w = patch.sum()
    return (u[0] + du * (xs * patch).sum() / w, u[0] + du * (ys * patch).sum() / w)


def order_positions(I, u, spacing, orders=(-2, -1, 0, 1, 2), half_width=None):
    """Measured x positions of diffraction orders expected at m * spacing along x."""
    hw = 0.3 * spacing if half_width is None else half_width
    return np.array([peak_position(I, u, (m * spacing, 0.0), hw)[0] for m in orders])


def fit_spacing(orders, positions):
    """Least-squares slope of position against order number, with its standard error."""
    (slope, _), cov = np.polyfit(orders, positions, 1, cov=True)
    return slope, float(np.sqrt(cov[0, 0]))


def power_in_disk(I, u, center, radius):
    X, Y = np.meshgrid(u, u)
    return float(I[(X - center[0]) ** 2 + (Y - center[1]) ** 2 <= radius**2].sum())


def order_powers(I, u, spacing, orders=(-2, -1, 0, 1, 2), radius=None):
    r = 0.4 * spacing if radius is None else radius
    return np.array([power_in_disk(I, u, (m * spacing, 0.0), r) for m in orders])


def azimuthal_profile(I, u, center=(0.0, 0.0), r_max=None, nbins=None):
    """Mean intensity in rings around `center`. Returns (r [m], profile).

    Default ring width = one screen sample; finer rings would be empty near the centre.
    Empty rings are returned as NaN.
    """
    X, Y = np.meshgrid(u - center[0], u - center[1])
    R = np.hypot(X, Y)
    r_max = R.max() if r_max is None else r_max
    if nbins is None:
        nbins = max(4, int(r_max / abs(u[1] - u[0])))
    edges = np.linspace(0, r_max, nbins + 1)
    idx = np.digitize(R.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    sums = np.bincount(idx[ok], I.ravel()[ok], nbins)
    counts = np.bincount(idx[ok], minlength=nbins)
    prof = np.divide(sums, counts, out=np.full(nbins, np.nan), where=counts > 0)
    return 0.5 * (edges[1:] + edges[:-1]), prof


def ring_radius(I, u, center=(0.0, 0.0), r_max=None, nbins=None):
    """Radius [m] of the brightest ring (parabolic refinement of the profile maximum)."""
    r, p = azimuthal_profile(I, u, center, r_max, nbins)
    p = np.nan_to_num(p)
    k = int(np.argmax(p))
    if 0 < k < len(p) - 1:
        a, b, c = p[k - 1], p[k], p[k + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        return float(r[k] + shift * (r[1] - r[0]))
    return float(r[k])


def winding_number(F, u, center, radius, npts=720):
    """Topological charge: total phase change of complex field F around a circle / 2*pi."""
    t = np.linspace(0, 2 * np.pi, npts, endpoint=False)
    xi = _index(u, center[0] + radius * np.cos(t))
    yi = _index(u, center[1] + radius * np.sin(t))
    re = map_coordinates(F.real, [yi, xi], order=1)
    im = map_coordinates(F.imag, [yi, xi], order=1)
    phase = np.unwrap(np.append(np.angle(re + 1j * im), np.angle(re[0] + 1j * im[0])))
    return float((phase[-1] - phase[0]) / (2 * np.pi))


def ncc(a, b):
    """Normalised cross-correlation of two images (1 = identical up to scale and offset)."""
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    return float((a * b).mean())


def nrmse(measured, model):
    """Normalised RMS error after scaling both images to unit total power."""
    m = measured / measured.sum()
    s = model / model.sum()
    return float(np.linalg.norm(m - s) / np.linalg.norm(s))


def fit_power_law(x, y, sigma=None):
    """Fit y = a * x**b. Returns (a, b) and their standard errors."""
    popt, pcov = curve_fit(lambda x, a, b: a * x**b, x, y, p0=(y[0], 0.7), sigma=sigma,
                           absolute_sigma=sigma is not None)
    return popt, np.sqrt(np.diag(pcov))
