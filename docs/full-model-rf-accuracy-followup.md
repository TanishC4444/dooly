# Accuracy-focused residual forest follow-up

The additional models did **not** improve the historical-test replay. They are archived as a rejected experiment; the existing selective RF, default bounds and extrapolation opt-in remain unchanged. No new GPU execution or timing label was collected.

The earlier sub-1% claim is an observation-weighted average dominated by decode, not an equal-phase average. The same corrected predictor can have both numbers without contradiction:

| Predictor/mode | All recorded observations MAPE | Equal-phase distinct-state MAPE | States worse than padded baseline |
|---|---:|---:|---:|
| Padded baseline | 2.996% | 8.656% | — |
| Previous accuracy-first RF, extrapolation allowed | **0.879%** | **1.849%** | 45 |
| Existing selective RF, extrapolation allowed | **0.995%** | **1.892%** | **2** |
| Existing selective RF, default bounded mode | 1.246% | 3.162% | 2 |
| New training-selected ensemble, extrapolation allowed | 1.103% | 2.104% | 2 |
| New ensemble, bounded mode | 1.356% | 3.390% | 2 |

The old accuracy-first extrapolation mode has 45 regressions, whereas its bounded counterpart had the previously discussed 30. Comparisons must use the same inference mode and averaging convention. The existing selective extrapolation result is approximately 1%, with a point estimate just under it; a 0.005 percentage point margin below 1% is not a robust guarantee. Counting distinct states once instead of repeated observations gives it 1.019% MAPE.

## What was tested

All original 556 training and 756 test clean measurements were revalidated, including real weights, matching scheduler/dispatcher state, actual capture sizes, physical rows and execution fingerprints from both TP ranks. Original operator tables keep their historical provenance. The padded baseline ID was preserved; no unpadded calibration or clock adjustment was introduced.

For each of prefill and mixed, training compared 24 candidates: basic versus richer features; ordinary RF, ExtraTrees, or an affine timing trend followed by an RF residual; depths 4/12 and leaf sizes 1/2; 300 trees per candidate. Four workload-held-out folds excluded all states owned by the held-out workloads. States shared across folds got one vote. Rich features included chunk/context distributions, attention-work proxies, padding ratio and existing per-call predictions from the four verified padded dense-linear operation keys. Values were queried at the same physical rows with the baseline's 8-row cache rounding. Cache hashes were frozen with the model.

No test labels selected a model, feature set or hyperparameter. Training selected shallow ExtraTrees using the original basic features for both phases (prefill depth 4/leaf 1; mixed depth 4/leaf 2). Decode retained the existing selective RF. The candidates were frozen before test replay. The chosen mixed model had 0.163% held-out training MAPE but 3.827% historical-test MAPE, illustrating that excellent finite training validation does not guarantee accuracy on the broader held-out workloads. This does not establish a particular physical GPU cause.

## What happened

| Phase, extrapolation allowed | Existing selective RF | New ensemble |
|---|---:|---:|
| Prefill | 1.812% | 1.810% |
| Mixed | 3.189% | 3.827% |
| Decode | 0.675% | 0.675% |

The tiny prefill change did not compensate for worse mixed accuracy. For the five states beyond 4,096 calibration tokens, error also increased from 0.716% to 0.821%. The old model remains the better accuracy choice on this replay. No alternative candidate was chosen afterward using its test score.

All historical test results here are development evidence: previous test regressions and results have informed method development. The original test is not newly independent merely because parameters were selected from training labels. A credible claim of universal or equal-phase sub-1% accuracy would require broader calibration coverage and fresh independent validation. Neither is established by this experiment.

## Artifacts and validation

The candidate passed 66 synthetic software checks covering the existing calibration, CLI, profile, padding and fingerprint contracts plus new feature/identity/padding and affine-trend tests. The candidate source/tests are archived here; rejected candidate code is not added to the production simulator. The production selective RF source hash is unchanged from the preceding investigation. Existing source/model artifacts are preserved.

`FROZEN.json`, `VALIDATION.json`, `RESULTS.json`, `predictions.jsonl`, `accuracy-model.pkl`, `full_model_accuracy.py` and `candidate-calibration-tests.py` retain the experiment. `CPU-COST.json` records candidate correction-only CPU costs without optimization. The native scikit-learn 1.7.2 replay source/environment and all evidence remain under `/mnt/nfs/tchauhan/dooly-rf-accuracy-followup` on mew0. Actual engine timings and fingerprints are in the original rigor experiment databases; no old operation profile was relabeled as new evidence. CUDA remained uninitialized throughout CPU model fitting/scoring.
