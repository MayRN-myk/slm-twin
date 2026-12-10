"""Masks to display on the SLM, one value per SLM pixel.

Amplitude-type masks return values in [0, 1]; phase masks return radians in
[0, 2*pi). All lengths are in SLM pixels unless the argument name says
otherwise. Shapes are (rows, columns) = (ny, nx).
"""

from __future__ import annotations

import numpy as np

from .grid import check_grating_period, pixel_coords


def _band(coord, center, width):
    """Exactly `width` pixels wide (for integer widths): center - w/2 <= coord < center + w/2."""
    return (coord >= center - width / 2) & (coord < center + width / 2)


def _binarise(values: np.ndarray) -> np.ndarray:
    return (values > 0.5).astype(float)


def grating(shape, period, kind="binary", duty=0.5, angle=0.0):
    """Line grating. kind = 'binary' or 'sinusoidal'; angle in radians from the x axis."""
    check_grating_period(period)
    X, Y = pixel_coords(shape)
    u = X * np.cos(angle) + Y * np.sin(angle)
    if kind == "sinusoidal":
        return 0.5 + 0.5 * np.cos(2 * np.pi * u / period)
    if kind == "binary":
        return (np.mod(u, period) / period < duty).astype(float)
    raise ValueError("kind must be 'binary' or 'sinusoidal'")


def slit(shape, width, height=None):
    """One vertical slit centred on the axis."""
    X, Y = pixel_coords(shape)
    h = shape[0] if height is None else height
    return (_band(X, 0.0, width) & _band(Y, 0.0, h)).astype(float)


def double_slit(shape, width, separation, height=None):
    """Two vertical slits, centre-to-centre `separation` apart."""
    X, Y = pixel_coords(shape)
    h = shape[0] if height is None else height
    s = _band(X, separation / 2, width) | _band(X, -separation / 2, width)
    return (s & _band(Y, 0.0, h)).astype(float)


def circular_aperture(shape, radius):
    X, Y = pixel_coords(shape)
    return (np.hypot(X, Y) <= radius).astype(float)


def fork(shape, charge, period, kind="sinusoidal"):
    """Fork hologram from Huang et al. (2012), Eq. (1), scaled to [0, 1].

    G = |exp(ikx) + exp(i*l*theta)|^2 / 4 = 1/2 + 1/2 cos(kx - l*theta).
    Diffraction order n carries an optical vortex of charge n*l.
    """
    check_grating_period(period)
    X, Y = pixel_coords(shape)
    theta = np.arctan2(Y, X)
    g = 0.5 + 0.5 * np.cos(2 * np.pi * X / period - charge * theta)
    if kind == "binary":
        return _binarise(g)
    if kind == "sinusoidal":
        return g
    raise ValueError("kind must be 'binary' or 'sinusoidal'")


def blazed_fork_phase(shape, charge, period):
    """Phase-only fork for a phase SLM: (kx - l*theta) mod 2*pi."""
    check_grating_period(period)
    X, Y = pixel_coords(shape)
    return np.mod(2 * np.pi * X / period - charge * np.arctan2(Y, X), 2 * np.pi)


def zone_plate(shape, pitch, focal_length, wavelength, kind="binary", radius=None):
    """Fresnel zone plate focusing at `focal_length` [m]; `pitch` is the SLM pixel pitch [m].

    Its local period at radius r is lambda*f/r, so it is displayable only out to
    r_max = lambda*f / (2*pitch); pixels beyond that are blanked.
    """
    X, Y = pixel_coords(shape)
    R = np.hypot(X, Y)
    r = R * pitch
    t = 0.5 + 0.5 * np.cos(np.pi * r**2 / (wavelength * focal_length))
    if kind == "binary":
        t = _binarise(t)
    r_nyquist = wavelength * focal_length / (2 * pitch) / pitch
    limit = r_nyquist if radius is None else min(radius, r_nyquist)
    t[R > limit] = 0.0
    return t
