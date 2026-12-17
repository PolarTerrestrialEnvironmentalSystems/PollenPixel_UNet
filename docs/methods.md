# Version D scope

Production advances from 1,000 to 20,000 BP in 500-year increments. Each later
age loads its own chain's preceding final weights and Gaussian128 map/confidence,
with a new AdamW optimizer. First-age weights are random (seed 20261210).
An independent 5 ka cold fit would be a different experiment.

The residual U-Net has base width 64. Twelve environmental bands and two one-hot
maps form the inputs. All corrected-label nonice output classes are retained,
including absent classes. Ice 220 is prescribed rather than learned. The exact
input/output ordering is frozen in the run plan.

| Setting | D production value |
|---|---:|
| Learning rate | 0.0018884888996818765 |
| Weight decay | 0.000024045918836208763 |
| Focal gamma | 4.466366771693331 |
| Modern input scale | 1.9062608521565076 |
| Predecessor input scale | 1.8745283725702642 |
| Confidence gate | 0.4 |
| Batch / tile | 8 / 256 pixels |
| Requested updates | 1500 (675 below legacy sparse-mass threshold) |
| Seed | 20261210 |
| Gaussian sigma / overlap | 64 / 128 pixels |

The archived `reference/final_reconstruction.json` is tuning history. Only six
values are read from it by `experiment.specs`; it is not the complete executed D
configuration. The runtime plan and implementation determine the actual policy.
Targets use (votes + 0.05) normalized across classes. Teacher forcing is .35 to
.08 toward modern categories. The original nondifferentiable temporal term is
retained at .18, threshold .60. No ecological smoothing, rare boost, specialist,
HNM, oversampling or ensemble is enabled. Final-step weights are used.

Production uses exploratory random 90/10 tile partitions and historical global
environmental normalization. Spatial assessment uses three geographically
separated D chains, fixed buffers and training-only statistics/normalization.
Those assessment chains do not provide the production map or predecessor.
Their complete original fold geometry is required. Earlier development exposure
limits interpretation as independent spatial testing; see the archived guide.

Training/inference ice is dynamic prescribed ice UNION original modern ALA ice.
Ice overrides water. The final presentation export additionally prescribes
corrected-label ice and separates freshwater 210 from ocean 255 using the static
Natural Earth 1:50-million land domain. It does not change training, validation,
confidence or feedback. Do not compare the adjusted map directly to raw model
inference expecting identical pixels.

Sensitivity snapshots are independent fresh fits anchored on the modern map at
each age, with exactly 1500 updates. They are a distinct experiment.
