# Appendix A. Hyperparameter tuning

The U-Net was first tuned on individual time slices. The parameters controlling the use of previous predictions were then tuned separately. The same three spatial cross-validation folds were used across time slices. Separate spatial test areas were reserved for final evaluation. All model fits used 1,500 optimizer updates.

## Stage 1A. Tuning base model parameters

**Parameters and selected values**

| Parameter | Search range | Selected value |
|---|---:|---:|
| Ecological smoothing temperature | 0.10–2.00 | 0.12918653733528832 |
| Focal loss exponent | 1–5 | 4.466366771693331 |
| Learning rate | 10⁻⁴ to 3 × 10⁻³ | 0.0018884888996818765 |
| Weight decay | 10⁻⁶ to 10⁻³ | 2.4045918836208763 × 10⁻⁵ |

**Method.** Thirty trials were completed using Optuna's tree-structured Parzen estimator.[^optuna] Each trial fitted nine independent models across three folds and three time slices (1,000, 12,000, and 18,000 years before present, yr BP). Learning rate and weight decay were sampled on logarithmic scales. The previous-map input and temporal loss were disabled. Complete trials were ranked by mean validation macro F1 across the nine fits. Macro F1 gives each scored vegetation class equal weight.

**Selection.** Trial 23 achieved the highest mean validation macro F1 of **0.460620**, with rare-class F1 of approximately **0.2342**. Its four parameter values were held fixed during subsequent tuning. These values were selected jointly through the trial-level comparison.

## Stage 1B. Tuning temporal parameters

**Parameters and selected values**

| Parameter | Search range | Selected value |
|---|---:|---:|
| Modern-map scale | 0.25–2.0 | 1.9062608521565076 |
| Previous-map scale | 0.25–2.0 | 1.8745283725702642 |
| Temporal loss weight | 0–0.40 | 0.0944138326016231 |

**Method.** With the Stage 1A values fixed, 30 trials were completed on 1,000 → 1,500 → 2,000 yr BP. A starting map was generated at 1,000 yr BP for each fold using only that fold's training data, with the previous-map input disabled. All trials within a fold used the same starting map. Each trial used this map as input at 1,500 yr BP and passed its own prediction forward to 2,000 yr BP. Trials were ranked by mean validation macro F1 across the two target slices and three spatial folds.

The three highest-ranked configurations were evaluated on 11,000 → 11,500 → 12,000 yr BP and 17,000 → 17,500 → 18,000 yr BP using their original parameter values. Each older sequence had its own starting map for each fold. Only the two target ages were scored. Folds and target ages received equal weight within each sequence, and the three sequences received equal weight in the final comparison.

**Selection.** Trial 14 achieved the highest mean validation macro F1 across the three sequences of **0.429105**. Its sequence scores were **0.689698**, **0.332537**, and **0.265081**, from the recent to the oldest sequence. The three temporal parameter values were selected together and held fixed during Stage 2.

## Stage 2. Final selection

**Parameters and selected values**

| Parameter | Values compared | Selected value |
|---|---|---:|
| Confidence gate for blending uncertain previous predictions with the modern map | 0.40, 0.50, 0.60 | **0.40** |
| Label pseudo-count for smoothing the training labels | 0.05, 0.10, 0.20 | **0.05** |

**Method.** The seven parameters selected in Stages 1A and 1B were held fixed. The confidence gate and label pseudo-count were varied one at a time around their Stage 1B values of 0.50 and 0.05. The preferred pair already had saved results, which were reused. Scores were averaged equally across folds and target slices within each sequence, then equally across the three sequences. The two leading configurations were evaluated using two additional random starts, giving three random starts per finalist. Final selection used the mean validation macro F1 across these starts. Rare-class scores were also examined.

**Selection.** Confidence gate **0.40** and pseudo-count **0.05** achieved mean validation macro F1 **0.432636**, with standard deviation **0.002817** across random starts. Gate 0.50 with pseudo-count 0.05 scored **0.428775**, with standard deviation **0.002309**. The selected pair scored higher in all three sequences, with mean scores of **0.691077**, **0.338572**, and **0.268260**. Its overall advantage was approximately **0.003861**, or **0.39 percentage points**.

A matched comparison at the original random start scored **0.429719** for the selected temporal configuration and **0.420098** with the previous-map input and temporal loss disabled. The paired improvement was approximately **0.009621**, or **0.96 percentage points**. This comparison used one random start, while the final selection score averaged three.

**Final evaluation.** The selected configuration comprises the nine values reported above. Stage-specific scores reflect their respective target ages and evaluation procedures.

[^optuna]: Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902).

## Saved results

- [Stage 1A trial table](stage_1a/step_a_cv_results.csv)
- [Stage 1B confirmation](stage_1b/finalists.json)
- [Stage 2 final selection](stage_2/final_selection.json)
