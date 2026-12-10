# SLM-Twin

**A calibrated digital twin of a pixelated spatial light modulator (SLM) for holographic beam shaping.**
It predicts the far field a real SLM produces (diffraction orders, pixel replicas, optical vortices),
calibrates the device from measurements, and validates the prediction on data it was not fitted to.

> **Status:** simulation core, test suite and lab pipeline complete. Validated end to end on a
> *synthetic* lab session (below). Real camera data: pending, lab sessions planned.

![held-out validation](figures/validation_measured_vs_model_session_01.png)

## Headline result (synthetic session)

Calibrated on a grating and two CSV measurements, the model predicts four held-out fork-hologram
vortices (charge l = 1 to 4) with **mean normalised cross-correlation 0.992** and
**0.87 % RMS ring-radius error**. Hidden parameters recovered: focal length 305.4 +- 0.6 mm
(true 306), fill factor 0.750 +- 0.001 (true 0.750), gamma 2.18 +- 0.04 (true 2.20).
Full table: [`data/processed/session_01/metrics.md`](data/processed/session_01/metrics.md).

These numbers come from synthetic camera frames with shot noise, read noise, 12-bit saturation
and an off-centre beam. They test the pipeline, not the physics; replace them with real data.

## Physics in five lines

The field after the SLM is the beam times the device transmittance, built from pixels of pitch p
whose clear window covers a fraction F of each pixel, with grey levels mapped through a measured
response curve. A lens of focal length f puts the Fourier transform of that field on the camera:

    I(u, v) ~ | FT{ A(x, y) t(x, y) } (u / lambda f, v / lambda f) |^2

The pixel grid repeats the pattern every lambda f / p under a sinc^2 envelope set by the window.
A fork hologram G = |exp(ikx) + exp(i l theta)|^2 (Huang et al., *Am. J. Phys.* 80, 211, 2012)
puts an optical vortex of charge n l into diffraction order n.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                                   # 23 analytic-limit and regression tests, ~4 s
python scripts/make_figures.py              # physics and numerics figures
python scripts/synthetic_lab_data.py        # fake lab session (~1 min)
python scripts/run_validation.py data/synthetic/session_01
```

For real data, record images as described in [`data/raw/README.md`](data/raw/README.md) and run
`python scripts/run_validation.py data/raw/<session>`.

## What makes it more than an FFT script

| Feature | Where |
| --- | --- |
| Device model: pitch, fill factor, quantisation, gamma, finite contrast | `src/slm_twin/device.py` |
| Fraunhofer (FFT), angular spectrum, and a matrix Fourier transform that evaluates the far field exactly at camera pixels | `src/slm_twin/propagation.py` |
| Sampling limits enforced with warnings (Nyquist, angular-spectrum aliasing) | `src/slm_twin/grid.py` |
| Calibration by weighted least squares with covariance; Monte Carlo error propagation | `src/slm_twin/calibration.py` |
| HDR merge of several exposures, dark subtraction, per-frame statistics | `src/slm_twin/io.py` |
| Calibrate on one data set, validate on another (no refitting) | `scripts/run_validation.py` |
| Tests against theory: Parseval, sinc^2, Airy 1.22 lambda f / D, double slit, replicas, 6.25 % grating efficiency, vortex winding number n l, zone-plate focus | `tests/` |

## Figures

| | |
| --- | --- |
| ![fork](figures/fig1_fork_far_field.png) | ![replicas](figures/fig2_pixel_replicas.png) |
| ![efficiency](figures/fig3_efficiency_map.png) | ![convergence](figures/fig4_convergence.png) |
| ![ring radius](figures/validation_ring_radius_session_01.png) | ![calibration](figures/calibration_fits_session_01.png) |

Design result: for an intensity-type fork, the +1 vortex holds 4.1 % of the incident power at fill
factor 1, 0.55 % at fill factor 0.6 (it scales as F^2 per axis), 9.3 % with binary grey levels,
and 97 % for an ideal blazed phase-only hologram.

## A bug the validation caught

The first validation run showed every model ring 2 % too large (z = -3 to -5). The cause was in the
pipeline, not the physics: the FFT screen grid (8.8 um) was coarser than the camera pixels (5.2 um),
and bilinear resampling widened the zero-order spot, so the fitted beam waist came out 2.3 % small.
Evaluating the far field directly at the camera pixels with a matrix Fourier transform removed the
bias: ring error fell from 2.0 % to 0.87 % RMS.

## Limitations

- Scalar, paraxial model; valid while pixel pitch is much larger than the wavelength (36 um vs 0.53 um).
- No pixel crosstalk (fringing fields) and no LCD thickness non-uniformity.
- Fill factor is quantised to 1 / oversample in the image model (1/8 by default).
- The beam-waist uncertainty comes from one fit's covariance and is optimistic (true error ~0.5 %).
- Camera assumed linear after dark subtraction; check by doubling exposure.

## Repository layout

```
src/slm_twin/   grid, masks, device, propagation, model, analysis, calibration, io
tests/          analytic-limit and recovery tests
scripts/        make_figures, synthetic_lab_data, run_validation, style.mplstyle
data/raw/       real sessions (camera frames + metadata.yaml), read-only
figures/        generated figures
docs/           progress log and technical note
```

## Reference

D. Huang, H. Timmers, A. Roberts, N. Shivaram and A. S. Sandhu, "A low-cost spatial light modulator
for use in undergraduate and graduate optics labs", *Am. J. Phys.* **80**, 211-215 (2012).
