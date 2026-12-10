# Validation results: session_01 (synthetic)

## Calibrated parameters

| Parameter | Value | 1-sigma |
| --- | --- | --- |
| gamma | 2.267 | 0.043 |
| leakage (1/contrast) | 0.0069 | 0.0049 |
| fill factor (x) | 0.747 | 0.001 |
| effective focal length | 305.40 mm | 0.58 mm |
| beam waist on SLM | 1.492 mm | 0.003 mm |

## Held-out validation (vortex forks)

| Mask | l | NCC (+-1 orders) | NRMSE | Ring measured [um] | Ring model [um] | Diff | z |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fork_l1 | 1 | 0.998 | 0.071 | 29.0 +- 0.1 | 29.2 +- 0.1 | -0.59 % | -1.57 |
| fork_l2 | 2 | 0.997 | 0.081 | 46.5 +- 0.2 | 46.6 +- 0.1 | -0.28 % | -0.62 |
| fork_l3 | 3 | 0.992 | 0.109 | 62.4 +- 0.3 | 62.4 +- 0.2 | +0.07 % | +0.13 |
| fork_l4 | 4 | 0.983 | 0.143 | 77.2 +- 0.5 | 78.1 +- 0.2 | -1.04 % | -1.58 |

Mean NCC: **0.993**. RMS ring-radius error: **0.62 %**.
