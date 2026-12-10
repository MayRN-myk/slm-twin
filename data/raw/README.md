# Recording a lab session

One folder per session: `data/raw/<session>/`. Never edit files here after recording.

## Files

```
metadata.yaml                    # copy of the template below, filled in at the bench
grey_response.csv                # grey,power_uW  (uniform grey fields, power meter)
replica_powers.csv               # order,ratio_to_zero  (pixel orders of a uniform 255 field)
<mask>_<exposure_us>us_<NN>.png  # e.g. grating_p8_500us_03.png  (.tif also works)
dark_<exposure_us>us_<NN>.png    # laser blocked, same exposures
```

Use the same mask names as in `metadata.yaml`. Use at least two exposures per mask (the
pipeline merges them so the zero order is never saturated) and 10 frames per exposure.

## Camera settings

Turn off auto-exposure, auto-gain and gamma. Save 16-bit PNG or TIFF if the camera allows it.
Check linearity once: double the exposure and confirm the counts double.

## Bench checklist

1. Camera at the focal plane: move it until the zero-order spot is smallest.
2. Record darks at every exposure you use.
3. Calibration grating (known period, `role: calibrate`) first, then the forks (`role: validate`).
4. Measure the grey-level response and pixel-order powers with a power meter or by summing camera images.
5. Write distances, exposure times and polariser angles into `metadata.yaml` as you go.

## metadata.yaml template

```yaml
session: 2026-12-XX bench B
wavelength_m: 5.32e-07
wavelength_sigma_m: 1.0e-09
focal_length_m: 0.300
focal_length_sigma_m: 0.006
camera_pixel_m: 5.2e-06
camera_saturation_counts: 4095
slm_pitch_m: 3.6e-05
slm_levels: 256
slm_region_px: 256
frames_per_exposure: 10
masks:
  grating_p8: {type: grating, period_px: 8, kind: binary}
  fork_l1: {type: fork, charge: 1, period_px: 8, kind: sinusoidal}
  fork_l2: {type: fork, charge: 2, period_px: 8, kind: sinusoidal}
  fork_l3: {type: fork, charge: 3, period_px: 8, kind: sinusoidal}
  fork_l4: {type: fork, charge: 4, period_px: 8, kind: sinusoidal}
calibration_role:
  grating_p8: calibrate
  fork_l1: validate
  fork_l2: validate
  fork_l3: validate
  fork_l4: validate
grey_response_csv: grey_response.csv
replica_csv: replica_powers.csv
```

If you use printed transparency masks instead of an SLM, set `slm_pitch_m` to the printer's
dot pitch, `slm_levels: 2`, and replace the grey-level CSV with `grey,power_uW` rows `0,<dark>`
and `1,<clear>`.
