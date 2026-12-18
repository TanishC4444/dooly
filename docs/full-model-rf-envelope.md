# Further regression reduction: no accuracy-preserving candidate accepted

**The investigation and two validation rounds are complete. Neither stricter policy met the requirement to reduce regressions without losing average accuracy, so the existing uncertainty RF remains unchanged.** Failed candidates are archived rather than deployed or reported as improvements.

## Fresh results

The two cohorts are different and must not be pooled or compared as a chronological error curve.

| Test | Current policy overall MAPE | Candidate overall MAPE | States worse than baseline | Worst added error, percentage points |
|---|---:|---:|---:|---:|
| First 20 untouched workloads, 112 states | 1.496% | 1.553% | 19 → 13 | 3.167 → 1.193 |
| Additional 12 untouched workloads, 63 states | 1.053% | 1.122% | 29 → 26 | 1.856 → 0.947 |

First test: 498 clean observations, zero exact development-state overlaps. Equal-phase MAPE improved slightly from 2.021% to 2.008%, but the recorded-step aggregate worsened and prefill accuracy fell. This failed the no-loss requirement.

The follow-up kept prefill and decode predictions exactly unchanged and retained only the previously selected mixed policy, without refitting mixed parameters. The first test was then explicitly development evidence. The additional confirmation used 324 clean observations across 12 new configurations, with zero exact development-state overlaps. Mixed MAPE worsened from 1.825% to 2.339%; equal-phase MAPE worsened from 1.623% to 1.794%. Its paired equal-phase interval was [0.000, 0.270] percentage point, with only three connected workload clusters; it is descriptive. The no-loss acceptance check failed again. No further model selection used these final labels.

## Why the 45 cases still regressed

On the earlier development cohort, the 45 remaining regressions were 33 wrong-direction corrections and 12 overshoots: 36 decode, seven mixed and two prefill. Twenty-nine used a shrunken correction, nine retained the reference prediction and seven used a local-bias adjustment. The worst mixed cases were local-bias adjustments that remained too large or had the wrong sign. For example, 448 prefill tokens plus five decoding requests measured 83.948 ms; baseline predicted 85.217 ms, while the uncertainty policy predicted 88.455 ms. Its added error was 3.857 percentage points.

Three concrete design weaknesses were investigated:

- Local bias was allowed to move predictions beyond the original correction or reverse direction. It could amplify a wrong adjustment.
- Nearby decode steps from the same workload could dominate a neighborhood. A count of 15 nearby states did not mean 15 independent pieces of evidence.
- Error tables mixed OOF errors from smaller fold-trained forests with true held-out errors from the fully trained, frozen reference. Those are different error distributions. The former were not reliable calibration intervals for the deployed reference.

The previous mixed/decode policies had selected tree-spread weight zero. Their logged zero spread therefore meant the spread contribution was disabled, not that every tree literally agreed. Empirical quantiles were risk heuristics, not calibrated prediction-interval guarantees. Earlier CPU decomposition also showed strong size sensitivity in the cached dense-operation predictions. The current investigation does not prove which real kernel, clock state or CPU action caused the full-model timing discrepancy.

## What was implemented and tested

The candidate used true held-out errors of the same frozen reference, only one nearest state per connected workload group, optional verified dense-operation timing features, and empirical sign/risk checks. It could choose among smaller corrections but had to remain between the baseline and the incumbent prediction. Per-phase connected-workload validation on reused data had to match or improve incumbent MAPE; otherwise it retained the incumbent. Decode changes failed that development constraint and were left unchanged.

The first policy looked promising in development: regressions 45 → 36, prefill MAPE 1.881% → 1.145%, mixed 2.805% → 1.785%, decode unchanged at 1.051%. These are development results, not independent performance. The fresh tests above show why those gains were not accepted.

There is one useful exact contract. For actual time a > 0, baseline b and incumbent p, choose p_new = b + alpha*(p-b), with 0 <= alpha <= 1. Convexity gives:

```
max(|p_new-a| - |b-a|, 0)
    <= alpha * max(|p-a| - |b-a|, 0)
```

Dividing by a gives the same guarantee for added percentage error. No new state worse than baseline can be introduced, and an existing positive added error cannot increase. Both fresh tests observed zero violations. However, shrinking an already useful correction can lose some of its gain while remaining better than baseline. Eight such states occurred in the first test and five in confirmation. This is why the harm contract alone does not satisfy the average-accuracy requirement.

A post-hoc diagnostic blended the confirmation candidate toward the incumbent at several smaller weights. Every tested nonzero weight still worsened recorded-step MAPE. Those diagnostics were not selected or deployed and are not fresh validation results. They indicate that simply weakening this same filter was not an accuracy-preserving solution on that cohort.

## Retained model and artifacts

Keep `/mnt/nfs/tchauhan/dooly-rf-uncertainty-cycle/uncertainty-model.pkl` and its existing adapter for the matching mew1 GPU pair and baseline. No new production default was installed. The candidate adapters remain reviewable experiments only.

Five synthetic CPU tests passed, including 300 checks with independently varied actual runtimes, no amplification/direction reversal, strong-correction retention, independent-neighbor deduplication, baseline identity, padding and actual-label independence. Both adapters matched their saved representative predictions exactly, recomputed the matching baseline identity and rejected missing operation profiles. Reuse audit revalidated the original 750 + 669 clean records and their per-rank fingerprints against saved values.

All development reused existing data and frozen RF weights. New GPU work collected validation labels only. Physical-row PaddingAwarePredictor, actual capture sizes and dispatcher eligibility, strict operation-cache checks, real checkpoint, separate clean/probe passes and DOOLY_EXECUTION_FINGERPRINT=1 were retained. Same mew1 GPU UUID pair, Qwen3-32B BF16 TP2, vLLM0.17.1/FlashInfer; no cross-host residual pooling. Existing operator extrapolations retain their provenance. GPU processes are released and source/cache/model hashes passed unchanged checks.

Artifacts: DIAGNOSIS.json, VALIDATION.json, FROZEN.json, original 20-workload RESULTS/FINDINGS, and confirmation/RESULTS.json, confirmation/FINDINGS.md, confirmation/POSTHOC-BLEND-DIAGNOSTIC.json. This report is the combined decision record. No universal sub-1%, zero-existing-regression, request-level or cross-deployment accuracy claim is established.
