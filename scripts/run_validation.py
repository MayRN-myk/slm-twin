"""Calibrate the SLM model on one set of measurements and validate it on another.

    python scripts/run_validation.py data/synthetic/session_01
    python scripts/run_validation.py data/raw/<your_session>

Steps
    1. Grey-level response (power-meter CSV)         -> gamma, leakage
    2. Pixel-order powers (CSV)                       -> fill factor
    3. Known grating on the camera                    -> effective focal length (screen scale)
                                                        and beam waist from the zero order
    4. Predict every 'validate' mask with the calibrated model (no refitting) and compare:
        NCC and NRMSE around the +-1 orders, vortex ring radius with uncertainties.
Results go to data/processed/<session>/ and figures/.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit

from slm_twin import Setup, SLMDevice, analysis, calibration, io, masks, simulate_on_camera

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(ROOT / "scripts" / "style.mplstyle")
OVERSAMPLE, SUBSAMPLE, HALF = 8, 2, 400    # model sampling; camera crop half-size [px]


# ---------------------------------------------------------------------------- loading
def load_session(folder):
    folder = Path(folder)
    meta = io.load_metadata(folder / "metadata.yaml")
    idx = io.index_session(folder)
    darks = {t: io.mean_frame(p)[0] for t, p in idx.pop("dark").items()}
    return folder, meta, idx, darks


def merged_image(idx_mask, darks, meta):
    """HDR image (counts/us) from the frame means, and one HDR image per frame index."""
    exps = sorted(idx_mask)
    sat = 0.95 * meta["camera_saturation_counts"] - max(np.median(d) for d in darks.values())
    means = [io.mean_frame(idx_mask[t], darks[t])[0] for t in exps]
    merged = io.hdr_merge(means, exps, sat)
    n_frames = min(len(idx_mask[t]) for t in exps)
    per_frame = [io.hdr_merge([io.load_image(idx_mask[t][k]) - darks[t] for t in exps], exps, sat)
                    for k in range(n_frames)]
    return merged, per_frame


def find_center(img):
    """Zero-order position (x, y) in camera pixels: brightest smoothed spot, then centroid."""
    sm = gaussian_filter(img, 2)
    iy, ix = np.unravel_index(np.argmax(sm), sm.shape)
    h = 6
    patch = img[iy - h:iy + h + 1, ix - h:ix + h + 1]
    ys, xs = np.mgrid[iy - h:iy + h + 1, ix - h:ix + h + 1]
    return (xs * patch).sum() / patch.sum(), (ys * patch).sum() / patch.sum()


def crop(img, center):
    cx, cy = int(round(center[0])), int(round(center[1]))
    return img[cy - HALF:cy + HALF + 1, cx - HALF:cx + HALF + 1]


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return np.array(rows, float).T


# ------------------------------------------------------------------------ calibration
def gaussian2d(xy, a, x0, y0, w, b):
    x, y = xy
    return a * np.exp(-2 * ((x - x0) ** 2 + (y - y0) ** 2) / w**2) + b


def calibrate_screen(img_crop, u, meta, period_px):
    lam, pitch = meta["wavelength_m"], meta["slm_pitch_m"]
    guess = lam * meta["focal_length_m"] / (period_px * pitch)
    orders = np.array([-3, -1, 0, 1, 3])               # binary grating: even orders vanish
    pos = analysis.order_positions(img_crop, u, guess, orders, half_width=0.25 * guess)
    spacing, s_err = analysis.fit_spacing(orders, pos)
    f_eff = spacing * period_px * pitch / lam
    f_sig = f_eff * np.hypot(s_err / spacing, meta["wavelength_sigma_m"] / lam)
    # beam waist on the SLM from the zero-order spot: w_far = lambda f / (pi w0)
    k = 12
    c = len(u) // 2
    patch = img_crop[c - k:c + k + 1, c - k:c + k + 1]
    X, Y = np.meshgrid(u[c - k:c + k + 1], u[c - k:c + k + 1])
    p0 = (patch.max(), 0, 0, 5 * (u[1] - u[0]), patch.min())
    popt, pcov = curve_fit(gaussian2d, (X.ravel(), Y.ravel()), patch.ravel(), p0=p0)
    w_far, w_far_err = abs(popt[3]), np.sqrt(pcov[3, 3])
    w0 = lam * f_eff / (np.pi * w_far)
    w0_sig = w0 * np.hypot(f_sig / f_eff, w_far_err / w_far)
    return {"spacing_m": spacing, "spacing_err_m": s_err, "f_eff_m": f_eff, "f_eff_sigma_m": f_sig,
            "w0_m": w0, "w0_sigma_m": w0_sig}


# ------------------------------------------------------------------------- validation
def subpixel_shift(center, pix):
    """Offset [m] between the integer crop centre and the true zero-order position."""
    return ((round(center[0]) - center[0]) * pix, (round(center[1]) - center[1]) * pix)


def model_on_camera(spec, device, setup, meta, u_cam, shift):
    """Model image on exactly the crop's pixels (matrix Fourier transform, no resampling)."""
    n = meta["slm_region_px"]
    mk = masks.fork((n, n), spec["charge"], spec["period_px"], spec["kind"])
    return simulate_on_camera(mk, device, setup, u_cam + shift[0], u_cam + shift[1],
                             OVERSAMPLE, SUBSAMPLE)


def order_box(u, x0, half):
    X, Y = np.meshgrid(u, u)
    return (np.abs(X - x0) < half) & (np.abs(Y) < half)


def main(folder):
    folder, meta, idx, darks = load_session(folder)
    out = ROOT / "data" / "processed" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    lam, pitch, pix = meta["wavelength_m"], meta["slm_pitch_m"], meta["camera_pixel_m"]
    results = {"session": meta["session"]}

    # 1-2. device parameters from the CSV measurements
    g, p = read_csv(folder / meta["grey_response_csv"])
    grey_fit = calibration.fit_grey_response(g, p, meta["slm_levels"])
    m, ratio = read_csv(folder / meta["replica_csv"])
    fill_fit = calibration.fit_fill_factor(m, ratio)
    results["device"] = {**{k: [v, grey_fit.stderr[k]] for k, v in grey_fit.params.items()},
                            "fill": [fill_fit.params["fill"], fill_fit.stderr["fill"]]}
    print("grey response:", grey_fit)
    print("fill factor:  ", fill_fit)

    # 3. screen scale and beam waist from the calibration grating
    cal_name = next(k for k, v in meta["calibration_role"].items() if v == "calibrate")
    merged, _ = merged_image(idx[cal_name], darks, meta)
    center = find_center(merged)
    u_cam = (np.arange(2 * HALF + 1) - HALF) * pix
    screen = calibrate_screen(crop(merged, center), u_cam, meta,
                              meta["masks"][cal_name]["period_px"])
    results["screen"] = screen
    print(f"f_eff = {screen['f_eff_m'] * 1e3:.2f} +- {screen['f_eff_sigma_m'] * 1e3:.2f} mm "
          f"(nominal {meta['focal_length_m'] * 1e3:.0f} mm); "
          f"w0 = {screen['w0_m'] * 1e3:.3f} +- {screen['w0_sigma_m'] * 1e3:.3f} mm")

    device = SLMDevice(pitch=pitch, fill_x=fill_fit.params["fill"], fill_y=fill_fit.params["fill"],
                       levels=meta["slm_levels"], gamma=grey_fit.params["gamma"],
                       leakage=grey_fit.params["leakage"])
    setup = Setup(wavelength=lam, focal_length=screen["f_eff_m"], beam_waist=screen["w0_m"])

    # 4. held-out validation
    val = [k for k, v in meta["calibration_role"].items() if v == "validate"]
    rows, panels = [], []
    rng = np.random.default_rng(0)
    for name in val:
        spec = meta["masks"][name]
        merged, frames = merged_image(idx[name], darks, meta)
        c = find_center(merged)
        meas = crop(merged, c)
        sh = subpixel_shift(c, pix)
        model = model_on_camera(spec, device, setup, meta, u_cam, sh)
        spacing = lam * setup.focal_length / (spec["period_px"] * pitch)
        oc = [(s * spacing - sh[0], -sh[1]) for s in (-1, 1)]    # order centres in crop coords
        box = order_box(u_cam, spacing, 0.45 * spacing) | order_box(u_cam, -spacing, 0.45 * spacing)
        ncc = analysis.ncc(meas[box], model[box])
        nrmse = analysis.nrmse(meas[box], model[box])
        r_meas_frames = [np.mean([analysis.ring_radius(crop(fr, c), u_cam, o, 0.45 * spacing)
                                  for o in oc]) for fr in frames]
        r_meas = float(np.mean(r_meas_frames))
        r_meas_err = float(np.std(r_meas_frames, ddof=1) / np.sqrt(len(frames)))
        r_mod0 = float(np.mean([analysis.ring_radius(model, u_cam, o, 0.45 * spacing) for o in oc]))
        # model uncertainty: ring radius scales as f / w0, so propagate those two by sampling
        fs = rng.normal(setup.focal_length, screen["f_eff_sigma_m"], 2000)
        ws = rng.normal(setup.beam_waist, screen["w0_sigma_m"], 2000)
        r_mod_s = r_mod0 * (fs / setup.focal_length) * (setup.beam_waist / ws)
        r_mod_err = float(np.std(r_mod_s, ddof=1))
        diff = (r_meas - r_mod0) / r_mod0
        z = (r_meas - r_mod0) / np.hypot(r_meas_err, r_mod_err)
        rows.append({"mask": name, "charge": spec["charge"], "ncc_pm1": ncc, "nrmse_pm1": nrmse,
                     "ring_meas_um": r_meas * 1e6, "ring_meas_err_um": r_meas_err * 1e6,
                     "ring_model_um": r_mod0 * 1e6, "ring_model_err_um": r_mod_err * 1e6,
                     "ring_diff_pct": 100 * diff, "z_score": z})
        panels.append((name, spec["charge"], meas, model, spacing))
        print(f"{name}: NCC(+-1) = {ncc:.3f}, NRMSE = {nrmse:.3f}, ring {r_meas * 1e6:.1f} +- "
              f"{r_meas_err * 1e6:.1f} um vs model {r_mod0 * 1e6:.1f} +- {r_mod_err * 1e6:.1f} um "
              f"({100 * diff:+.2f} %, z = {z:+.2f})")
    results["validation"] = rows
    results["summary"] = {
        "mean_ncc_pm1": float(np.mean([r["ncc_pm1"] for r in rows])),
        "rms_ring_error_pct": float(np.sqrt(np.mean([r["ring_diff_pct"] ** 2 for r in rows]))),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    write_markdown(results, out / "metrics.md")
    make_figures(panels, rows, grey_fit, fill_fit, g, p, m, ratio, meta, folder.name, u_cam)
    print("summary:", results["summary"])
    print("wrote", out / "metrics.md")


def write_markdown(res, path):
    d, s = res["device"], res["screen"]
    lines = [f"# Validation results: {res['session']}", "",
             "## Calibrated parameters", "",
             "| Parameter | Value | 1-sigma |", "| --- | --- | --- |",
             f"| gamma | {d['gamma'][0]:.3f} | {d['gamma'][1]:.3f} |",
             f"| leakage (1/contrast) | {d['leakage'][0]:.4f} | {d['leakage'][1]:.4f} |",
             f"| fill factor (x) | {d['fill'][0]:.3f} | {d['fill'][1]:.3f} |",
             f"| effective focal length | {s['f_eff_m'] * 1e3:.2f} mm | {s['f_eff_sigma_m'] * 1e3:.2f} mm |",
             f"| beam waist on SLM | {s['w0_m'] * 1e3:.3f} mm | {s['w0_sigma_m'] * 1e3:.3f} mm |", "",
             "## Held-out validation (vortex forks)", "",
             "| Mask | l | NCC (+-1 orders) | NRMSE | Ring measured [um] | Ring model [um] | Diff | z |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["validation"]:
        lines.append(f"| {r['mask']} | {r['charge']} | {r['ncc_pm1']:.3f} | {r['nrmse_pm1']:.3f} | "
                     f"{r['ring_meas_um']:.1f} +- {r['ring_meas_err_um']:.1f} | "
                     f"{r['ring_model_um']:.1f} +- {r['ring_model_err_um']:.1f} | "
                     f"{r['ring_diff_pct']:+.2f} % | {r['z_score']:+.2f} |")
    sm = res["summary"]
    lines += ["", f"Mean NCC: **{sm['mean_ncc_pm1']:.3f}**. "
              f"RMS ring-radius error: **{sm['rms_ring_error_pct']:.2f} %**."]
    Path(path).write_text("\n".join(lines) + "\n")


def make_figures(panels, rows, grey_fit, fill_fit, g, p, m, ratio, meta, tag, u_cam):
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    # measured vs model, +1 order of each fork
    fig, ax = plt.subplots(2, len(panels), figsize=(3 * len(panels), 6.6), layout="constrained")
    for j, (_name, charge, meas, model, spacing) in enumerate(panels):
        sel = np.abs(u_cam) < 0.35 * spacing
        xs = np.abs(u_cam - spacing) < 0.35 * spacing
        ext = [-0.35 * spacing * 1e3, 0.35 * spacing * 1e3] * 2
        for i, (img, lab) in enumerate([(meas, "measured"), (model, "model")]):
            sub = img[np.ix_(sel, xs)]
            ax[i, j].imshow(sub / sub.max(), extent=ext, origin="lower")
            ax[i, j].set_title(f"l = {charge}, {lab}")
            ax[i, j].set_xlabel("mm")
        ax[0, j].text(0.03, 0.05, f"NCC {rows[j]['ncc_pm1']:.3f}", transform=ax[0, j].transAxes,
                      color="w", fontsize=9)
    fig.suptitle("Held-out validation: +1 order of each fork hologram")
    fig.savefig(figdir / f"validation_measured_vs_model_{tag}.png")
    plt.close(fig)

    # ring radius vs charge
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ls = np.array([r["charge"] for r in rows])
    ax.errorbar(ls, [r["ring_meas_um"] for r in rows], [r["ring_meas_err_um"] for r in rows],
                fmt="o", label="measured", capsize=3)
    ax.errorbar(ls + 0.06, [r["ring_model_um"] for r in rows], [r["ring_model_err_um"] for r in rows],
                fmt="s", mfc="none", label="calibrated model", capsize=3)
    (a, b), (ea, eb) = analysis.fit_power_law(ls.astype(float), np.array([r["ring_meas_um"] for r in rows]))
    lf = np.linspace(1, ls.max(), 50)
    ax.plot(lf, a * lf**b, "k:", lw=1, label=f"fit r = {a:.0f} l^{b:.2f}")
    ax.set_xlabel("topological charge l")
    ax.set_ylabel("ring radius [um]")
    ax.legend()
    fig.savefig(figdir / f"validation_ring_radius_{tag}.png")
    plt.close(fig)

    # calibration fits
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    gg = np.linspace(0, 255, 200)
    ax[0].plot(g, p, "o", label="measured")
    ax[0].plot(gg, calibration.grey_response(gg, *grey_fit.params.values(), meta["slm_levels"]),
               label=f"fit, gamma = {grey_fit.params['gamma']:.2f}")
    ax[0].set_xlabel("grey level")
    ax[0].set_ylabel("power [uW]")
    ax[0].legend()
    mm = np.linspace(-3.3, 3.3, 300)
    ax[1].semilogy(m, ratio, "o", label="measured")
    ax[1].semilogy(mm, calibration.replica_ratio(mm, fill_fit.params["fill"]) + 1e-6,
                   label=f"sinc^2 fit, fill = {fill_fit.params['fill']:.3f}")
    ax[1].set_xlabel("pixel order m")
    ax[1].set_ylabel("P_m / P_0")
    ax[1].legend()
    fig.savefig(figdir / f"calibration_fits_{tag}.png")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "synthetic" / "session_01")
