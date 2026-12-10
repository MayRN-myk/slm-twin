"""Sampling grids, coordinates and the sampling limits the rest of the code enforces.

Convention used everywhere: for an axis with n samples, index n // 2 is the
optical axis (coordinate 0). This matches numpy's fftshift, so a field and its
centred Fourier transform share the same "centre pixel".
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


class SamplingWarning(UserWarning):
    """Raised when a simulation parameter breaks a sampling limit."""


@dataclass(frozen=True)
class Grid:
    """A square sampling grid: n samples of spacing dx [m] along x and y."""

    n: int
    dx: float

    def __post_init__(self) -> None:
        if self.n < 2 or self.dx <= 0:
            raise ValueError("Grid needs n >= 2 and dx > 0")

    @property
    def x(self) -> np.ndarray:
        """Sample positions [m], zero at index n // 2."""
        return (np.arange(self.n) - self.n // 2) * self.dx

    @property
    def fx(self) -> np.ndarray:
        """Centred spatial frequencies [1/m] matching fftshift ordering."""
        return (np.arange(self.n) - self.n // 2) / (self.n * self.dx)

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x, self.x)


def pixel_coords(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (X, Y) for an array of `shape`, zero at (ny // 2, nx // 2)."""
    ny, nx = shape
    return np.meshgrid(np.arange(nx) - nx // 2, np.arange(ny) - ny // 2)


def check_grating_period(period_px: float) -> None:
    """A displayed grating needs at least 2 pixels per period (Nyquist)."""
    if period_px < 2:
        warnings.warn(
            f"grating period {period_px:.2f} px < 2 px: the SLM cannot display it "
            "and the pattern aliases",
            SamplingWarning,
            stacklevel=3,
        )


def max_deflection_angle(pitch: float, wavelength: float) -> float:
    """Largest first-order angle an SLM of this pitch can produce [rad]."""
    return float(np.arcsin(min(1.0, wavelength / (2 * pitch))))


def asm_max_distance(n: int, dx: float, wavelength: float) -> float:
    """Longest distance [m] the angular-spectrum transfer function is sampled without aliasing.

    The transfer-function phase 2*pi*z*sqrt(1/lambda^2 - fx^2) must change by
    less than pi between neighbouring frequency samples, which gives
    z <= n * dx^2 / lambda for paraxial fields.
    """
    return n * dx**2 / wavelength


def next_pow2(n: int) -> int:
    return int(2 ** np.ceil(np.log2(max(1, n))))
