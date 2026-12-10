"""Physics and numerics figures (simulation only). Run: python scripts/make_figures.py"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from slm_twin import Setup, SLMDevice, analysis, fraunhofer, fraunhofer_mft, masks, simulate

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.style.use(ROOT / "scripts" / "style.mplstyle")
P, LAM, F = 36e-6, 532e-9, 0.3


def log_img(I, decades=4):
    return np.log10(np.maximum(I / I.max(), 10.0**-decades))


def fig_fork():
    setup = Setup(wavelength=LAM, focal_length=F, beam_waist=1.2e-3)
    m = masks.fork((256, 256), 3, 8, kind="binary")
    Ff, u, _ = simulate(m, SLMDevice(levels=2), setup, pad_to=2048)
    I = np.abs(Ff) ** 2
    sp = LAM * F / (8 * P)
    sel = np.abs(u) < 3.5 * sp
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    ax[0].imshow(m[88:168, 88:168], cmap="gray")
    ax[0].set_title("Binary fork hologram, l = 3 (centre)")
    ax[0].axis("off")
    ext = [u[sel][0] * 1e3, u[sel][-1] * 1e3] * 2
    im = ax[1].imshow(log_img(I[np.ix_(sel, sel)]), extent=ext, origin="lower")
    for n, lab in [(-3, "+9"), (-1, "+3"), (1, "-3"), (3, "-9")]:
        ax[1].annotate(lab, (n * sp * 1e3, 0.35 * sp * 1e3), color="w", ha="center", fontsize=9)
    ax[1].set_title("Far field (log): order n carries charge -n l")
    ax[1].set_xlabel("x [mm]")
    ax[1].set_ylabel("y [mm]")
    fig.colorbar(im, ax=ax[1], label="log10 I / Imax")
    fig.savefig(FIG / "fig1_fork_far_field.png")
    plt.close(fig)


def fig_replicas():
    fill, os_ = 0.6, 10
    dev = SLMDevice(fill_x=fill, fill_y=fill)
    amp = dev.render(np.ones((40, 40)), os_)
    Ff, u = fraunhofer(amp, P / os_, LAM, F, pad_to=2048)
    I = np.abs(Ff) ** 2
    sp = LAM * F / P
    sel = np.abs(u) < 3.4 * sp
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ext = [u[sel][0] * 1e3, u[sel][-1] * 1e3] * 2
    ax[0].imshow(log_img(I[np.ix_(sel, sel)], 5), extent=ext, origin="lower")
    ax[0].set_title(f"Uniform SLM, fill factor {fill}: pixel orders")
    ax[0].set_xlabel("x [mm]")
    row = I[len(u) // 2]
    ax[1].semilogy(u[sel] * 1e3, row[sel] / row.max() + 1e-9, lw=1, label="simulation")
    ax[1].semilogy(u[sel] * 1e3, np.sinc(fill * P * u[sel] / (LAM * F)) ** 2, "--",
                    label="window envelope sinc^2")
    ax[1].set_ylim(1e-5, 2)
    ax[1].set_xlabel("x [mm]")
    ax[1].set_title(f"Orders every lambda f / p = {sp * 1e3:.2f} mm")
    ax[1].legend(loc="lower center")
    fig.savefig(FIG / "fig2_pixel_replicas.png")
    plt.close(fig)


def first_order_efficiency(device, setup, os_, phase=None, charge=1, period=8, n=128):
    m = np.ones((n, n)) if phase is not None else masks.fork((n, n), charge, period)
    ph = None if phase is None else masks.blazed_fork_phase((n, n), charge, period)
    Ff, u, P_in = simulate(m, device, setup, os_, 2048, phase=ph)
    sp = setup.wavelength * setup.focal_length / (period * device.pitch)
    # the intensity fork's charge +l vortex is at -sp; a blazed phase sends its light to +sp
    side = 1 if phase is not None else -1
    return analysis.power_in_disk(np.abs(Ff) ** 2, u, (side * sp, 0), 0.45 * sp) / P_in


def fig_efficiency_map():
    setup = Setup(wavelength=LAM, focal_length=F, beam_waist=0.8e-3)
    fills = np.round(np.arange(0.4, 1.01, 0.1), 2)
    levels = [2, 4, 8, 16, 64, 256]
    eff = np.zeros((len(levels), len(fills)))
    for i, L in enumerate(levels):
        for j, fl in enumerate(fills):
            eff[i, j] = first_order_efficiency(SLMDevice(fill_x=fl, fill_y=fl, levels=L), setup, 10)
    phase_eff = first_order_efficiency(SLMDevice(), setup, 1, phase=True)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    im = ax.imshow(100 * eff, origin="lower", aspect="auto", cmap="viridis",
                    extent=[fills[0] - 0.05, fills[-1] + 0.05, -0.5, len(levels) - 0.5])
    for i in range(len(levels)):
        for j in range(len(fills)):
            ax.text(fills[j], i, f"{100 * eff[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="w" if eff[i, j] < eff.max() * 0.6 else "k")
    ax.set_yticks(range(len(levels)), [str(v) for v in levels])
    ax.set_xlabel("fill factor (per axis)")
    ax.set_ylabel("grey levels")
    ax.set_title(f"+1 vortex efficiency [%], intensity fork (l = 1)\n"
                 f"ideal blazed phase-only fork: {100 * phase_eff:.0f} %")
    fig.colorbar(im, ax=ax, label="% of incident power")
    fig.savefig(FIG / "fig3_efficiency_map.png")
    plt.close(fig)
    return eff, phase_eff


def fig_convergence():
    fill = 0.5
    oss = np.array([2, 4, 8, 16, 32])
    err = []
    for k in oss:
        amp = SLMDevice(fill_x=fill, fill_y=fill).render(np.ones((16, 16)), int(k))
        Ff, u = fraunhofer(amp, P / k, LAM, F, pad_to=next_pow(2 * amp.shape[0]))
        I = np.abs(Ff) ** 2
        sp = LAM * F / P
        p = analysis.order_powers(I, u, sp, orders=(0, 1), radius=0.3 * sp)
        err.append(abs(p[1] / p[0] / np.sinc(fill) ** 2 - 1))
    setup = Setup(wavelength=LAM, focal_length=F, beam_waist=1.2e-3)
    m = masks.fork((256, 256), 2, 8)
    sp = LAM * F / (8 * P)
    pads, radii = [256, 512, 1024, 2048, 4096], []
    for n in pads:
        Ff, u, _ = simulate(m, SLMDevice(), setup, pad_to=n)
        radii.append(analysis.ring_radius(np.abs(Ff) ** 2, u, (sp, 0), 0.45 * sp))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(oss, err, "o-", label="pixel-order error vs sinc^2")
    ax[0].loglog(oss, err[0] * (oss / oss[0]) ** -2.0, "k:", label="slope -2")
    ax[0].set_xticks(oss, [str(k) for k in oss])
    ax[0].minorticks_off()
    ax[0].set_xlabel("sub-pixel oversampling factor")
    ax[0].set_ylabel("relative error, P1/P0")
    ax[0].legend()
    ax[0].set_title("Fill-factor model converges as 1/s^2")
    ax[1].semilogx(pads, np.array(radii) * 1e6, "o-", base=2)
    ax[1].set_xlabel("FFT size (zero padding)")
    ax[1].set_ylabel("ring radius, l = 2 [um]")
    ax[1].set_title("Padding refines sampling; result converges")
    fig.savefig(FIG / "fig4_convergence.png")
    plt.close(fig)
    return err, radii


def next_pow(n):
    return int(2 ** np.ceil(np.log2(n)))


def benchmark():
    """FFT then crop, versus MFT straight onto an 801 x 801 camera window."""
    rng = np.random.default_rng(0)
    field = rng.normal(size=(2048, 2048)) + 0j
    t = time.perf_counter()
    fraunhofer(field, P / 8, LAM, F, pad_to=8192)    # pad needed for ~2 um screen sampling
    t_fft = time.perf_counter() - t
    ux = (np.arange(801) - 400) * 2.2e-6
    t = time.perf_counter()
    fraunhofer_mft(field, P / 8, LAM, F, ux)
    t_mft = time.perf_counter() - t
    return t_fft, t_mft


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_fork()
    fig_replicas()
    eff, pe = fig_efficiency_map()
    print(f"+1 efficiency: fill 1.0 / 256 levels = {100 * eff[-1, -1]:.2f} %, "
          f"fill 0.6 = {100 * eff[-1, 2]:.2f} %, phase-only = {100 * pe:.1f} %")
    err, radii = fig_convergence()
    print("oversampling errors:", np.round(err, 5), " ring radii [um]:", np.round(np.array(radii) * 1e6, 2))
    t_fft, t_mft = benchmark()
    print(f"FFT (8192^2, then crop) {t_fft:.2f} s vs MFT onto 801^2 camera window {t_mft:.2f} s "
            f"-> {t_fft / t_mft:.1f}x")
