"""SLM-Twin: a calibrated digital twin of a pixelated spatial light modulator."""

from . import analysis, calibration, io, masks
from .device import SLMDevice
from .grid import Grid, SamplingWarning
from .model import Setup, simulate, simulate_on_camera
from .propagation import angular_spectrum, fraunhofer, fraunhofer_mft, intensity

__all__ = [
    "Grid",
    "SLMDevice",
    "SamplingWarning",
    "Setup",
    "analysis",
    "angular_spectrum",
    "calibration",
    "fraunhofer",
    "fraunhofer_mft",
    "intensity",
    "io",
    "masks",
    "simulate",
    "simulate_on_camera",
]
__version__ = "0.1.0"
