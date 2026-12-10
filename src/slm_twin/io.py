"""Camera images in, clean linear intensity maps out.

Expected folder layout for one measurement (see data/raw/README.md):
    data/raw/<session>/metadata.yaml
    data/raw/<session>/<mask>_<exposure_us>us_<frame>.png   (or .tif)
    data/raw/<session>/dark_<exposure_us>us_<frame>.png
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


def load_image(path) -> np.ndarray:
    """Grey image as float. Colour images are summed over channels (no gamma applied)."""
    img = np.asarray(Image.open(path), dtype=float)
    return img.sum(axis=2) if img.ndim == 3 else img


def load_metadata(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_metadata(meta: dict, path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)


_NAME = re.compile(r"(?P<mask>.+)_(?P<exp>\d+)us_(?P<frame>\d+)\.(png|tif|tiff)$")


def index_session(folder) -> dict:
    """Group image files as {mask: {exposure_us: [paths...]}}."""
    out: dict = {}
    for p in sorted(Path(folder).iterdir()):
        m = _NAME.match(p.name)
        if m:
            out.setdefault(m["mask"], {}).setdefault(int(m["exp"]), []).append(p)
    return out


def mean_frame(paths, dark=None) -> tuple[np.ndarray, np.ndarray]:
    """Average of several frames minus the dark frame; also the per-pixel standard error."""
    stack = np.stack([load_image(p) for p in paths])
    mean = stack.mean(axis=0) - (0.0 if dark is None else dark)
    sem = stack.std(axis=0, ddof=1) / np.sqrt(len(stack)) if len(stack) > 1 else np.zeros_like(mean)
    return mean, sem


def hdr_merge(images, exposures, saturation) -> np.ndarray:
    """Merge dark-subtracted frames taken at several exposures into one linear map.

    Each pixel is the exposure-weighted mean of image / exposure over the frames
    in which it is below `saturation` (counts). Longer exposures get more weight
    because their relative shot noise is lower.
    """
    num = np.zeros_like(np.asarray(images[0], float))
    den = np.zeros_like(num)
    for img, t in zip(images, exposures, strict=True):
        ok = img < saturation
        num += np.where(ok, img, 0.0)          # weight t times img / t
        den += np.where(ok, t, 0.0)
    out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return np.clip(out, 0, None)


def camera_axis(n_pixels: int, pixel_size: float) -> np.ndarray:
    """Physical coordinate [m] of camera columns, zero at n // 2 (same convention as the model)."""
    return (np.arange(n_pixels) - n_pixels // 2) * pixel_size
