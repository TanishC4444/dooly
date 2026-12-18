# Selective residual RF: regression investigation and fix

This CPU-only follow-up reduced regressions against padded DoolySim from **30 of 168 states to 2**, with no remaining regression over 0.5 percentage point. It retained **99.18% of the original phase-balanced accuracy gain**. There is a small average-accuracy cost; this is not a free improvement or a guarantee that every step improves.

| State MAPE, % | Padded baseline | Previous bounded RF | Selective bounded RF |
|---|---:|---:|---:|
| Prefill | 10.590 | 2.946 | 2.946 |
| Mixed | 14.658 | 5.840 | 5.840 |
| Decode | 0.719 | 0.564 | 0.700 |
| **Equal weight per phase** | **8.656** | **3.117** | **3.162** |

| Regression against baseline | Previous RF | Selective RF |
|---|---:|---:|
| States with increased error | 30 | 2 |
| Added error greater than 0.5 percentage point | 2 | 0 |
| Worst added state error, percentage points | 1.169 | 0.331 |
| Mean positive added error across all states, percentage points | 0.04257 | 0.00230 |

## Why the original 30 states got worse

All were decode-only batches with 1–4 scheduled tokens: two batch-1, eleven batch-2, seven batch-3 and ten batch-4 states. Nineteen corrections moved in the wrong direction; eleven went in the right direction but overshot the measured runtime. No prefill or mixed state regressed against baseline in this sample.

The baseline was already close: median original error among these states was 0.215%. The median absolute RF adjustment was just 0.080 ms. A learned adjustment that small can still worsen an already good prediction. The forest was selected for average MAPE improvement, not a promise of per-state improvement. The previous support guard only tested coverage, so these in-coverage weak corrections were allowed through.

For the worst original regression, the scheduler had two decode requests with contexts [196, 3585]. Actual median time was 26.660 ms, padded baseline was 26.722 ms, and the old RF predicted 27.034 ms. Baseline error was 0.233%, old RF error 1.402%. This was a wrong-direction correction, not an unpadded lookup.

The median repeat-time coefficient of variation among the 30 states was 0.481%. Nine old RF predictions lay inside the observed repeat-time range. Runtime variability is therefore relevant to tiny residuals, but these data do not identify clocks, CPU scheduling or any particular kernel as the physical cause. Overshoot/wrong-direction describes the prediction failure; it is not a clock diagnosis. No new GPU runs were used.

All 556 original training and 756 original test measurement records were revalidated, including physical-row padding, actual captures/dispatch and execution fingerprints on both ranks. The historical operation tables retain their original provenance. The residual fit still targets the same padded baseline.

## What changed

Algorithm version 3 learns a small phase-specific correction policy from workload-held-out training predictions. It applies a soft threshold and shrink factor to the RF's estimated log ratio:

```
z = RF estimate of log(actual_time / padded_prediction)
z_selective = alpha * sign(z) * max(abs(z) - deadband, 0)
final_prediction = padded_prediction * exp(z_selective)
```

Inference uses the forest estimate, never an unknown actual time. Only phases whose mean harmful correction cost exceeds 25% of their net held-out validation gain are eligible for shrinking. Among policies within 0.01 percentage point of the original validation MAPE, selection minimizes positive added error, then regression count, then MAPE. Each state gets one vote even if it appears in several validation folds.

Training selected unchanged policies for prefill and mixed, and alpha=0.5/deadband=0.005 for decode. Roughly, decode corrections smaller than 0.5% are skipped; the remaining log correction is halved after subtracting that threshold. This is an empirical noise margin, not a statistically calibrated confidence interval or a per-tree uncertainty estimate.

The forest weights and hyperparameters are unchanged. Native training through `fit_cached` produced exactly the same forest tree values/thresholds and the same selected policies as the replay. New cache keys use algorithm version 3; old artifacts without a policy retain their original predictions. Both bounded and explicit extrapolation modes apply the policy. Padding, baseline-identity, complete-operation-cache and execution-evidence contracts are retained.

## Accuracy trade-off and remaining risk

Prefill and mixed predictions are exactly preserved. Decode gives up most of its small previous accuracy benefit (0.564% to 0.700%, still below the 0.719% baseline). Overall phase-balanced error increases by 0.045 percentage point, retaining 99.18% of the improvement over baseline. Across the 168 states, 82 predictions have higher error than the previous RF; this mostly means useful corrections were reduced or skipped, not that those states now exceed baseline error. Two states still exceed baseline error, so zero regressions is not established.

With extrapolation allowed, phase-balanced error changes from 1.849% to 1.892%, and regressing states fall from 45 to 2. Beyond 4,096 scheduled tokens, five unseen full-model calibration states retain 0.716% MAPE; prefill/mixed predictions, including these larger states, are unchanged. Operator tables already covered these sizes; this is not a claim of extrapolation beyond all operator measurements.

The connected-workload bootstrap interval for the extra error versus the old bounded RF is [0.017, 0.077] percentage point. The small cost is measurable; it should not be called zero or statistically equivalent. Since this is a reused development set, these intervals do not establish performance on a fresh deployment or account for the method-development choice.

## Evaluation provenance and checks

The original test's regressions motivated the method. Parameters were fitted only from original training labels, and the policy artifact was frozen before each historical-test replay. Nevertheless, the old test is no longer untouched: this is development evidence, not fresh independent confirmation.

Revision 1 softened all phases, reduced regressions to two, but raised phase-balanced MAPE to 3.229%. It was too conservative. Revision 2 adds the training risk-to-gain condition, preserving high-signal phases; this development choice followed the first replay. Both results are preserved under `revision1/` remotely. No claims are based on silently choosing the best test candidate.

The final replay scores 750 observations across 168 states, excluding six exact original-training overlaps. Original frozen artifacts are preserved. No model execution, clock change or new GPU trace occurred; CPU processes kept CUDA uninitialized. The focused calibration/CLI/profile/padding/fingerprint suite passed **64 tests** with `DOOLY_EXECUTION_FINGERPRINT=1`. Cache reuse without refitting and exact integrated forest/policy equivalence were verified. CPU correction costs are recorded separately in `CPU-COST.json` without optimization.

Use the integrated artifact path/hash in `INTEGRATED-CHECK.json` with the recorded padded baseline ID; the native environment is scikit-learn 1.7.2. Do not substitute a new simulator baseline without recomputing residuals and retraining. `RUN-MANIFEST.json`, `FROZEN.json`, `TRAIN-SELECTION.json`, `predictions.jsonl` and `REGRESSION-DIAGNOSIS.json` retain the supporting data. Remote experiment directory: `/mnt/nfs/tchauhan/dooly-rf-selective-20261217` on mew0.
