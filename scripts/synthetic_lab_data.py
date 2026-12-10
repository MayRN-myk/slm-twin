"""
A hidden "true" device and bench (slightly different from the nominal values in
metadata.yaml) produce camera frames with shot noise, read noise, background,
12-bit saturation and an off-centre beam. The validation script must recover
the truth from these files alone, exactly as it will with real data.

    python scripts/synthetic_lab_data.py            # writes data/synthetic/session_01
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from slm_twin import Setup, SLMDevice, calibration, io, masks, simulate_on_camera

OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "session_01"

# ---- hidden truth (the pipeline never reads these) --------------------------------
TRUE_DEVICE = SLMDevice(pitch=36e-6, fill_x=0.75, fill_y=0.75, levels=256, gamma=2.2,
                        leakage=0.004)
TRUE_SETUP = Setup(wavelength=532e-9, focal_length=0.306, beam_waist=1.5e-3)
CAM_OFFSET_PX = (37, -21)              # beam hits the camera off-centre (x, y)

# ---- nominal values written to metadata (what you would know in the lab) ------------
META = {
    "session": "session_01 (synthetic)",
    "wavelength_m": 532e-9, "wavelength_sigma_m": 1e-9,
    "focal_length_m": 0.300, "focal_length_sigma_m": 0.006,
    "camera_pixel_m": 5.2e-6, "camera_saturation_counts": 4095,
    "slm_pitch_m": 36e-6, "slm_levels": 256, "slm_region_px": 256,
    "frames_per_exposure": 10,
    "masks": {
        "grating_p8": {"type": "grating", "period_px": 8, "kind": "binary"},
        "fork_l1": {"type": "fork", "charge": 1, "period_px": 8, "kind": "sinusoidal"},
        "fork_l2": {"type": "fork", "charge": 2, "period_px": 8, "kind": "sinusoidal"},
        "fork_l3": {"type": "fork", "charge": 3, "period_px": 8, "kind": "sinusoidal"},
        "fork_l4": {"type": "fork", "charge": 4, "period_px": 8, "kind": "sinusoidal"},
    },
    "calibration_role": {"grating_p8": "calibrate", "fork_l1": "validate", "fork_l2": "validate",
                    "fork_l3": "validate", "fork_l4": "validate"},
    "grey_response_csv": "grey_response.csv",
    "replica_csv": "replica_powers.csv",
}
CAM_N = 1024
EXPOSURES_US = [50, 500, 5000]
OVERSAMPLE = 8
SUBSAMPLE = 2          # 2 x 2 points per camera pixel: the pixel integrates over its area


def make_mask(spec, n):
    if spec["type"] == "grating":
        return masks.grating((n, n), spec["period_px"], spec["kind"])
    return masks.fork((n, n), spec["charge"], spec["period_px"], spec["kind"])


def camera_axes(pixel, offset):
    """Position of each camera pixel centre relative to the optical axis [m]."""
    xc = (np.arange(CAM_N) - CAM_N // 2 - offset[0]) * pixel
    yc = (np.arange(CAM_N) - CAM_N // 2 - offset[1]) * pixel
    return xc, yc


def expose(rate, t_us, rng):
    """Counts for exposure t: Poisson shot noise, background, read noise, 12-bit clip."""
    electrons = rng.poisson(np.clip(rate * t_us + 20.0, 0, None))
    counts = electrons + rng.normal(0, 3.0, rate.shape)
    return np.clip(np.rint(counts), 0, META["camera_saturation_counts"]).astype(np.uint16)


def main(seed=7):
    rng = np.random.default_rng(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    n = META["slm_region_px"]
    peak_rate = None
    for name, spec in META["masks"].items():
        xc, yc = camera_axes(META["camera_pixel_m"], CAM_OFFSET_PX)
        img = simulate_on_camera(make_mask(spec, n), TRUE_DEVICE, TRUE_SETUP, xc, yc,OVERSAMPLE, SUBSAMPLE)
        if peak_rate is None:                      # same laser power for every mask
            peak_rate = 3.0 * META["camera_saturation_counts"] / (EXPOSURES_US[-1] * img.max())
        rate = img * peak_rate
        for t in EXPOSURES_US:
            for k in range(META["frames_per_exposure"]):
                Image.fromarray(expose(rate, t, rng)).save(OUT / f"{name}_{t}us_{k:02d}.png")
    for t in EXPOSURES_US:
        for k in range(META["frames_per_exposure"]):
            dark = expose(np.zeros((CAM_N, CAM_N)), t, rng)
            Image.fromarray(dark).save(OUT / f"dark_{t}us_{k:02d}.png")

    # grey-level response measured with a power meter (uW), 2 % noise
    g = np.linspace(0, 255, 16).round()
    p = calibration.grey_response(g, TRUE_DEVICE.gamma, TRUE_DEVICE.leakage, 850.0)
    p = p * (1 + 0.02 * rng.normal(size=g.size))
    with open(OUT / "grey_response.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["grey", "power_uW"])
        w.writerows(zip(g.astype(int), np.round(p, 3), strict=True))

    # pixel-order powers relative to the zero order (uniform grey 255), 3 % noise
    m = np.array([-3, -2, -1, 1, 2, 3])
    r = calibration.replica_ratio(m, TRUE_DEVICE.fill_x) * (1 + 0.03 * rng.normal(size=m.size))
    with open(OUT / "replica_powers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "ratio_to_zero"])
        w.writerows(zip(m, np.round(r, 5), strict=True))

    io.save_metadata(META, OUT / "metadata.yaml")
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT}")


if __name__ == "__main__":
    main()
