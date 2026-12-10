"""Free-space propagation: Fraunhofer (lens focal plane) and angular spectrum (any z).

Both use orthonormal FFTs, so total power is conserved exactly (Parseval):
sum(|E_in|^2) == sum(|E_out|^2). The tests check this.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import fft as sfft

from .grid import SamplingWarning, asm_max_distance, next_pow2


def embed(field: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad `field` into an n x n array, keeping its centre pixel at (n//2, n//2)."""
    ny, nx = field.shape
    if n < max(ny, nx):
        raise ValueError("pad size smaller than the field")
    out = np.zeros((n, n), dtype=complex)
    y0, x0 = n // 2 - ny // 2, n // 2 - nx // 2
    out[y0:y0 + ny, x0:x0 + nx] = field
    return out


def fraunhofer(field, dx, wavelength, focal_length, pad_to=None):
    """Field in the back focal plane of a lens of focal length f.

    Parameters
    ----------
    field : complex field just after the SLM, sampled at spacing dx [m]
    pad_to : FFT size; default = next power of two >= 2 * field size.
             Padding refines the screen sampling but adds no resolution.

    Returns
    -------
    F : complex far field (fftshift-centred, orthonormal scaling)
    u : screen coordinate [m] for each row/column of F
    """
    n = pad_to or next_pow2(2 * max(field.shape))
    E = embed(np.asarray(field, complex), n)
    F = sfft.fftshift(sfft.fft2(sfft.ifftshift(E), norm="ortho", workers=-1))
    u = wavelength * focal_length * (np.arange(n) - n // 2) / (n * dx)
    return F, u


def fraunhofer_mft(field, dx, wavelength, focal_length, ux, uy=None, dtype=np.complex128):
    """Far field evaluated exactly at chosen screen coordinates (matrix Fourier transform).

    Unlike the FFT, the output grid is free: use it to sample the far field at a
    camera's pixel centres, or to zoom into one diffraction order, with no
    interpolation. Cost is O(N_out * N_in^2) via two matrix products.

    Normalised so that on the FFT's own grid it equals `fraunhofer` (orthonormal):
    each output sample is scaled by dx * du / (lambda f).
    """
    uy = ux if uy is None else uy
    ny, nx = field.shape
    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dx
    lf = wavelength * focal_length
    Ax = np.exp(-2j * np.pi * np.outer(ux, x) / lf).astype(dtype)
    Ay = np.exp(-2j * np.pi * np.outer(uy, y) / lf).astype(dtype)
    dux = abs(ux[1] - ux[0]) if len(ux) > 1 else 1.0
    duy = abs(uy[1] - uy[0]) if len(uy) > 1 else 1.0
    scale = dx * np.sqrt(dux * duy) / lf
    return scale * (Ay @ np.asarray(field, dtype) @ Ax.T)


def angular_spectrum(field, dx, wavelength, z, check=True):
    """Propagate `field` a distance z [m]; exact within scalar optics, evanescent waves dropped."""
    ny, nx = field.shape
    if check and z > asm_max_distance(max(ny, nx), dx, wavelength):
        warnings.warn(
            f"z = {z:.3g} m exceeds the angular-spectrum limit "
            f"{asm_max_distance(max(ny, nx), dx, wavelength):.3g} m: pad the field "
            "or use the Fraunhofer form",
            SamplingWarning,
            stacklevel=2,
        )
    fx = sfft.fftfreq(nx, dx)
    fy = sfft.fftfreq(ny, dx)
    FX, FY = np.meshgrid(fx, fy)
    arg = 1.0 / wavelength**2 - FX**2 - FY**2
    H = np.where(arg > 0, np.exp(2j * np.pi * z * np.sqrt(np.maximum(arg, 0.0))), 0.0)
    return sfft.ifft2(sfft.fft2(field, workers=-1) * H, workers=-1)


def intensity(field: np.ndarray) -> np.ndarray:
    return np.abs(field) ** 2
