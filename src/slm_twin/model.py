"""Forward model: mask -> device -> Gaussian beam -> lens -> far field."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .device import SLMDevice
from .grid import pixel_coords
from .propagation import fraunhofer, fraunhofer_mft


@dataclass
class Setup:
    wavelength: float = 532e-9     # [m]
    focal_length: float = 0.3      # Fourier lens [m]
    beam_waist: float = 2e-3       # 1/e^2 intensity radius on the SLM [m]


def gaussian_beam(shape, w_px):
    """Gaussian amplitude with 1/e^2 intensity radius w_px (in grid samples)."""
    X, Y = pixel_coords(shape)
    return np.exp(-(X**2 + Y**2) / w_px**2)


def _field(mask, device, setup, oversample, phase):
    amp = device.render(mask, oversample)
    dx = device.pitch / oversample
    beam = gaussian_beam(amp.shape, setup.beam_waist / dx)
    field = amp * beam
    if phase is not None:
        field = field * np.exp(1j * np.kron(phase, np.ones((oversample, oversample))))
    return field, dx, float(np.sum(beam**2))


def simulate_on_camera(mask, device: SLMDevice, setup: Setup, ux, uy=None, oversample=1,
                       subsample=1, phase=None):
    """Intensity a camera would record at pixel centres ux, uy [m].

    `subsample` > 1 averages subsample x subsample points inside each pixel,
    mimicking the pixel's finite area. Uses the matrix Fourier transform, so the
    result is exact at the camera pixels (no interpolation).
    """
    uy = ux if uy is None else uy
    field, dx, _ = _field(mask, device, setup, oversample, phase)
    if subsample == 1:
        return np.abs(fraunhofer_mft(field, dx, setup.wavelength, setup.focal_length, ux, uy)) ** 2
    px, py = ux[1] - ux[0], uy[1] - uy[0]
    offs = (np.arange(subsample) + 0.5) / subsample - 0.5
    sx = (ux[:, None] + offs[None, :] * px).ravel()
    sy = (uy[:, None] + offs[None, :] * py).ravel()
    I = np.abs(fraunhofer_mft(field, dx, setup.wavelength, setup.focal_length, sx, sy)) ** 2
    return I.reshape(len(uy), subsample, len(ux), subsample).mean(axis=(1, 3))


def simulate(mask, device: SLMDevice, setup: Setup, oversample=1, pad_to=None, phase=None):
    """Far field of `mask` shown on `device`, lit by the Gaussian beam in `setup`.

    Returns (F, u, P_in): complex far field, screen coordinate [m], and the
    beam power arriving on the SLM (so efficiencies are P_order / P_in).
    """
    field, dx, P_in = _field(mask, device, setup, oversample, phase)
    F, u = fraunhofer(field, dx, setup.wavelength, setup.focal_length, pad_to)
    return F, u, P_in
