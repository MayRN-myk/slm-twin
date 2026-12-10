"""The device layer: what a real pixelated SLM does to the mask you send it.

A mask value v in [0, 1] is the intensity transmission you *ask* for. The
device then:
  1. quantises it to one of `levels` grey levels,
  2. maps grey level g to intensity transmission through its response curve
     T(g) = leakage + (1 - leakage) * (g / g_max) ** gamma,
  3. shows it through a clear window that covers only fill_x * fill_y of
     each pixel (the rest is wiring and the transistor).
The optical field picks up the amplitude sqrt(T).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SLMDevice:
    pitch: float = 36e-6       # pixel pitch [m]
    fill_x: float = 1.0        # clear-window width / pitch
    fill_y: float = 1.0        # clear-window height / pitch
    levels: int = 256          # number of grey levels
    gamma: float = 1.0         # exponent of the grey-level response
    leakage: float = 0.0       # transmission of a fully dark pixel (1 / contrast ratio)

    def __post_init__(self) -> None:
        for name in ("fill_x", "fill_y"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.levels < 2:
            raise ValueError("levels must be >= 2")

    @property
    def fill_factor(self) -> float:
        return self.fill_x * self.fill_y

    def to_grey(self, values: np.ndarray) -> np.ndarray:
        v = np.clip(np.asarray(values, float), 0.0, 1.0)
        return np.rint(v * (self.levels - 1)).astype(int)

    def intensity_transmission(self, grey: np.ndarray) -> np.ndarray:
        t = (np.asarray(grey, float) / (self.levels - 1)) ** self.gamma
        return self.leakage + (1.0 - self.leakage) * t

    def amplitude(self, values: np.ndarray) -> np.ndarray:
        """Field amplitude per pixel after quantisation and the response curve."""
        return np.sqrt(self.intensity_transmission(self.to_grey(values)))

    def window(self, oversample: int) -> np.ndarray:
        """One pixel drawn as an oversample x oversample block: 1 in the clear window."""
        cell = np.zeros((oversample, oversample))
        wx = max(1, int(round(self.fill_x * oversample)))
        wy = max(1, int(round(self.fill_y * oversample)))
        y0, x0 = (oversample - wy) // 2, (oversample - wx) // 2
        cell[y0:y0 + wy, x0:x0 + wx] = 1.0
        return cell

    def render(self, values: np.ndarray, oversample: int = 1) -> np.ndarray:
        """Amplitude transmittance on a grid oversample times finer than the pixels."""
        amp = self.amplitude(values)
        if oversample == 1:
            if self.fill_factor < 1:
                raise ValueError("fill factor < 1 needs oversample > 1 to be resolved")
            return amp
        return np.kron(amp, self.window(oversample))
