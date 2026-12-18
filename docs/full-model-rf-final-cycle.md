# Final accuracy cycle: fresh independent evaluation

The recommended artifact is **reference-model.pkl**, the existing residual-RF algorithm trained on the expanded calibration. The proposed complex candidate was not superior and is not promoted. Best reference results require explicit `allow_extrapolation=True`; bounded reference results are 2.007% observation-weighted / 3.349% equal-phase MAPE. The production default remains bounded.

The fresh reference result is **1.288% observation-weighted / 1.496% equal-phase MAPE**. This does not replicate the older mew0 sub-1% headline. The fresh test is broader and on a separately calibrated GPU group. It demonstrates improvement over the matched 2.976% / 4.850% padded baseline, not improvement over an unmatched historical dataset.

Regression risk remains substantial: 48 of 184 reference states worsened (42 decode, five mixed, one prefill), including 41 by more than 0.5 percentage point. Worst added error was 2.267 points. The older two-regression result did not generalize. The more complex candidate had 47 regressions/34 material regressions but slightly worse average accuracy. No final labels were used to retune either model.

The optimized candidate did not beat the same-calibration reference on this fresh final test. Retain the reference for deployment; no post-test retuning was performed.

| Phase | Padded baseline | Same-calibration residual RF | Optimized candidate |
|---|---:|---:|---:|
| decode | 1.988% | 1.239% | 1.327% |
| mixed | 4.558% | 2.309% | 2.386% |
| prefill | 8.004% | 0.941% | 1.005% |
| **Equal weight per phase** | **4.850%** | **1.496%** | **1.573%** |

Above corrections explicitly allow extrapolation beyond learned support. Default bounded results remain separate in RESULTS.json. Observation-weighted MAPE is 2.976% / 1.288% / 1.353%, respectively. Do not combine one averaging convention's baseline with another's corrected result.

Calibration used 64 workload configurations, 1257 clean observations and 250 states. Final testing used 32 previously untouched workload configurations with three clean repeats; 750 observations and 184 states remain after excluding 0 exact calibration-state overlaps. Models, policies, source, plans and operation tables were frozen before final test collection. No model selection/refitting used final labels.

Scoring initially stopped on missing all-gather lookup entries above 33 requests. A private cache was extended to 64 requests/batch using the already-frozen operation RFs, with every old table entry preserved exactly. Training residuals were recomputed under the new baseline identity and all models were refit with fixed parameters; all training predictions, targets, tree values/thresholds, affine trends and correction policies were exactly unchanged. No final latency labels were used for the repair or model selection. Original pre-repair sources/models/cache identities are archived. Results inside original operator-cache coverage and the larger-batch subset are recorded separately in RESULTS.json; the full test remains primary. See CACHE-REPAIR.json.

The prior 0.995% aggregate was on mew0. Its GPUs were busy; this experiment used the free GPU0/1 pair on mew1 and collected a separate calibration. Full-model residual labels were never pooled across incompatible GPU identities. Existing real checkpoint bytes, operation tables, error diagnosis and code were reused. Prior percentages are not matched comparisons to this new dataset.

Earlier mixed errors clustered around 768/1536 prompt-token batches, mostly outside CUDA graph eligibility. Targeted calibration expands prompt sizes, 1–32 decoding backgrounds, heterogeneous contexts and multiple arriving prompt requests. Final workloads include intermediate sizes, unseen batch/context combinations and sizes above the 6160-token fitting ceiling. Initial context-setup states above that ceiling were excluded from fitting under the pre-freeze addendum, while raw records were preserved; the same exclusion was applied to both models. Exact scheduler states observed anywhere in calibration collection are excluded from independent final scores. Candidate validation holds out whole workloads, large-token configurations and a middle size band; training excludes all states owned by those held-out workloads. Selection averages regime errors with a small harmful-correction penalty, then fits soft-threshold/shrink policies from held-out training predictions. Available folds and all candidate scores are in VALIDATION.json.

Candidates compare RF, ExtraTrees and an affine full-model timing trend plus RF residual; basic versus richer scheduler and verified dense per-call timing features. Trees/depth/leaf settings are predeclared. The reference is algorithm-version-3 residual RF trained on the same new calibration and 300 trees. This separates better calibration coverage from changes to the correction model. Training selection and additional evaluation metrics are preserved; no best test candidate is silently substituted.

Regression counts against baseline: {"reference_bounded": {"worse_than_baseline": 43, "material_gt_0_5_points": 37, "worst_added_error_points": 2.2667480031825136, "mean_positive_added_error_points": 0.2537349617876252}, "reference_extrapolation": {"worse_than_baseline": 48, "material_gt_0_5_points": 41, "worst_added_error_points": 2.2667480031825136, "mean_positive_added_error_points": 0.28696008670909495}, "optimized_bounded": {"worse_than_baseline": 44, "material_gt_0_5_points": 32, "worst_added_error_points": 1.995090148219637, "mean_positive_added_error_points": 0.18485299630735907}, "optimized_extrapolation": {"worse_than_baseline": 47, "material_gt_0_5_points": 34, "worst_added_error_points": 1.995090148219637, "mean_positive_added_error_points": 0.19484583607105344}}

Connected-workload bootstrap comparisons (optimized minus control, percentage points): {"padded_base": {"delta_phase_balanced_mape_points": -3.277510666563457, "interval_95": [-3.836688636328572, -2.2954659106069863], "clusters": 18, "valid_resamples": 9998, "grouping": "Connected workload components sharing exact scheduler states", "limitation": null}, "reference_extrapolation": {"delta_phase_balanced_mape_points": 0.07626610621837639, "interval_95": [-0.19371196471041427, 0.2217929940597451], "clusters": 18, "valid_resamples": 9998, "grouping": "Connected workload components sharing exact scheduler states", "limitation": null}}

These intervals describe the finite tested configurations, not new deployments. Few connected clusters can limit inference. Per-phase tails, maximum error, WAPE, repeated-run variability and bounded results are recorded in RESULTS.json. A sub-1% aggregate is not sub-1% in every phase.

Every clean label has matching actual capture sizes, dispatcher eligibility, physical rows and device fingerprints from both TP ranks. Traced diagnostic passes are separate from clean labels. CPU replay uses strict PaddingAwarePredictor inventory/cache checks. Historical operator tables keep their own provenance. Baseline identity is 8810fe0f238898af7fe6ddf616330f161ea1a82f81d24cff0b9c5775558b9ef7; model/source hashes are in FROZEN.json and INPUTS.json. Existing cached operator attention predictions beyond their measured batch range remain extrapolations, not newly profiled ground truth. The final tests include larger batches so this limitation is visible rather than hidden.

GPU collection processes are released between stages; foreign jobs are not killed. CPU inference never initialized CUDA and was invariant to actual timing labels. Correction-only CPU costs are retained without optimization. Driver checks the original source/cache/profile DB hashes before reporting completion.

Scope: one real checkpoint, BF16, TP2 A100, vLLM0.17.1/FlashInfer, synchronous engine steps, synthetic fixed requests. This does not establish request-level simulator accuracy, production P99, cross-model transfer or universally regression-free prediction. Artifacts: PROTOCOL.json, train/test configs and databases, separate probes/clean records, VALIDATION.json, FROZEN.json, models.pkl, predictions.jsonl and RESULTS.json.

The candidate bounded score uses the same reference token/basic-feature support mask for a matched comparison. Rich candidate features do not receive an additional bounds check in this experimental API. The primary accuracy mode explicitly allows extrapolation; the production simulator default is not silently replaced.

Native software checks: 66 tests and 134 subtests passed. The separate synthetic connected-workload/size/gap split contract passed after strengthening the splitter to keep all owners of shared states together. The existing operation-cache strict preflight also passed without CUDA initialization.

Recommended reference improvement over baseline: 3.354 percentage points of equal-phase MAPE; connected-workload 95% bootstrap interval [2.200, 3.945] points across 18 clusters. This describes the tested workload population, not new deployments.

Calibration collection took approximately 912 seconds; fresh test collection 590 seconds, including startup, diagnostics and warmups. Counts: 192 clean calibration runs, 96 clean final runs, 96 diagnostic attempts and 768 whole-workload warmups, excluding engine initialization. This is broad calibration, not proof of a minimal profiling budget. CPU reference correction had a median cost of 12.65 ms/query in this test.

The standalone recommended artifact was verified through the existing public FullModelResidualPredictor, with the baseline identity independently recomputed from the frozen source, test deployment and expanded cache. All 10 representative cases matched saved predictions exactly, including larger sizes and operation-cache expansion cases; CUDA remained uninitialized. See REFERENCE-API-CHECK.json.

To consume the model in the pinned scikit-learn 1.7.2 environment, use the frozen `source` tree and private `cache-expanded` directory. Load the trusted `reference-model.pkl` and construct:

```python
corrected = FullModelResidualPredictor(
    padded, artifact, current_baseline_id, allow_extrapolation=True
)
ms = corrected.estimate_step_latency(scheduler_output, eligible=dispatcher_eligible)
```

`padded` must use the calibrated capture sizes, verified keys and the matching expanded operation cache. No actual runtime or new GPU trace is required for future prediction. A different GPU group, checkpoint or simulator baseline needs compatible residuals; do not transplant this artifact to mew0 and assume the same accuracy.
