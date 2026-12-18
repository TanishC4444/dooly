# Empirical uncertainty follow-up: untouched configurations

The empirical uncertainty policy is useful as an **opt-in regression-risk reduction mode**. On the fresh configurations it reduced regressing states from 57 to 45 and material regressions (>0.5 percentage point) from 41 to 29. Mean positive added error fell from 0.407 to 0.253 percentage point per state. The secondary workload-clustered bootstrap supports lower observed regression frequency/harm within this test population.

Average accuracy improved only modestly: equal-phase MAPE 1.973% to 1.912%; observation-weighted MAPE 1.300% to 1.288%. The paired equal-phase difference interval is [-0.196, +0.095] percentage point, so superiority in mean accuracy is not established. Decode MAPE slightly worsened (1.032% to 1.051%). Worst added state error barely improved (3.907 to 3.857 percentage points). This does not establish zero regressions or sub-1% overall accuracy.

The earlier 48 regressions were development findings on 184 states. The new matched comparison is 57 versus 45 regressions on 153 fresh states; comparing 48 directly with 45 would mix datasets. The frozen reference RF is unchanged. The new mode combines that RF with local error evidence; the existing default simulator path has not been silently changed.

| Phase | Padded baseline | Frozen reference RF | Empirical uncertainty/local-bias policy |
|---|---:|---:|---:|
| decode | 1.431% | 1.032% | 1.051% |
| mixed | 3.192% | 3.004% | 2.805% |
| prefill | 6.952% | 1.884% | 1.881% |

Equal-phase MAPE: {"padded_base": 3.858063615810836, "reference": 1.9734501001637812, "uncertainty": 1.9124365190622816}.
Observation MAPE: {"padded_base": 2.3022632648289827, "reference": 1.3002504432729183, "uncertainty": 1.2882307410091338}.
Regressions: {"reference": {"worse_than_baseline": 57, "material_gt_0_5": 41, "worst_added_error_points": 3.9070188522465332, "mean_positive_added_error": 0.40740714391663935}, "uncertainty": {"worse_than_baseline": 45, "material_gt_0_5": 29, "worst_added_error_points": 3.8566337772394648, "mean_positive_added_error": 0.2529197437994179}}.
Paired workload-component comparison, new minus reference percentage points: {"delta_phase_balanced_mape_points": -0.061013581101499355, "interval_95": [-0.19583884550788067, 0.09516195701274163], "clusters": 14, "valid_resamples": 9903, "grouping": "Connected workload components sharing exact scheduler states", "limitation": null}.

Final sample: 28 untouched configurations, 153 distinct states and 669 observations after excluding 0 exact states observed in development. Reference model weights were unchanged. Gate parameters and code were frozen before new GPU collection. The earlier final test was explicitly reused as development and never presented as fresh validation here.

The original 48 regressions comprised 29 wrong-direction adjustments and 19 overshoots, mostly decode. Mixed failures included the 1280-token region, multiple arriving prompts and a partially chunked large-batch setup. Original timing variation was much smaller than many added errors; no physical clock/kernel cause was proven.

The policy estimates local errors using out-of-fold original calibration predictions plus old development errors. It checks phase, graph eligibility, single/multiple prefill category, nearest-neighbor distance and tree spread. It projects empirical error scenarios, optionally corrects local bias, shrinks the correction or falls back to baseline when support/risk checks fail. Tree agreement alone is never treated as proof. Confidence is empirical and not a guaranteed calibrated interval.

Selection used connected workload holdouts of the old development dataset, with all owners of shared states kept together. Original calibration error tables used workload-disjoint OOF estimates rather than in-sample errors. Policy objective was MAPE plus 0.5 times mean positive added error. All trials are in VALIDATION.json. No final labels were used for choosing policies, thresholds, bias weights or neighbor count.

Decisions by phase: {"prefill": {"reference": 12, "shrink": 2}, "mixed": {"unsupported": 2, "bias": 12, "baseline": 3}, "decode": {"shrink": 60, "reference": 43, "baseline": 19}}. Correction CPU cost: {"calls": 153, "median_ms": 35.125317983329296, "mean_ms": 35.2219059253781}. This run used no new RF training labels beyond prior data; new GPU work was final validation only. Real checkpoint, BF16 TP2, same mew1 GPU UUID pair, vLLM0.17.1/FlashInfer, physical-row padding and DOOLY_EXECUTION_FINGERPRINT=1 were retained. Every clean timing has matching dispatcher/capture/physical rows and per-rank execution evidence from separate diagnostic passes. Strict baseline lookup coverage is required. Existing batch-size operation extrapolations retain their recorded provenance.

Limitations: one checkpoint/deployment, synthetic requests and fixed output lengths, engine-step latency rather than request-level TTFT/ITL/throughput. Fresh configurations are mostly interpolation among expanded development sizes, not a new beyond-8192 extrapolation claim. No zero-regression or universal sub-1% guarantee. Apply the old reference or new artifact only to its matching baseline identity and cache. Full records/provenance remain in the SQLite database and clean JSONL. No post-test retuning was performed.

## What the diagnosis established

Of the original 48 development regressions, 43 were inside every original basic-feature min/max bound. Marginal feature bounds therefore did not detect most problematic combinations. Rechecking all 750 underlying clean records and per-rank fingerprints confirmed the saved timing/prediction values matched their original records exactly.

At 1,280 prefill tokens, increasing background requests from three to twelve changed the baseline prediction from 219.039 to 235.104 ms (+16.065 ms). Of that predicted change, 15.464 ms came from the cached dense-linear components; attention contributed 0.369 ms. Clean observed full-step time changed by only 3.363 ms (234.417 to 237.780 ms). Thus the baseline's size sensitivity and thin residual coverage around this region help explain the mixed prediction pattern. This is attribution of **simulator predictions**, not proof that a particular real GPU kernel caused the full-step discrepancy. It does not replace separate MLP/clock diagnosis.

The largest predicted linear changes were `aten::linear_b4621842` +5.260 ms, `aten::linear_2ddecdea` +4.536 ms, `aten::linear_9480745a` +2.994 ms and `aten::linear_13723a0f` +2.673 ms, including recorded operation multiplicities. Strict padded CPU replay reproduced the original baseline exactly, with the same policy-generated execution rows. Full lookup contributions are in REUSE-AUDIT.json.

## Verification and use

Five new synthetic CPU contract tests passed, covering confidently wrong trees, supported strong corrections, insufficient/distant support, bias direction reversal, baseline identity, physical-row validation and independence from actual timing labels. The adapter reproduced all nine representative saved prediction cases exactly, independently recomputed the matching baseline identity and rejected missing operation profiles. CUDA remained uninitialized for fitting/scoring and these checks. Fresh records retain actual captures, eligibility, physical rows, flags and both-rank device evidence.

The artifact is `uncertainty-model.pkl`, with its frozen code in `uncertainty.py`. `api.py` provides `UncertaintyAwarePredictor(padded, artifact, baseline_id)` over the existing strict padded-baseline facade. Use the pinned scikit-learn 1.7.2 environment, frozen source tree and `/mnt/nfs/tchauhan/dooly-rf-final-cycle/cache-expanded`. This artifact is specific to the matching mew1 GPU pair/checkpoint/backend/baseline. Future inference needs scheduler state and dispatcher eligibility, not a new GPU execution or measured runtime.

The adapter was added separately after model freeze and checked without modifying the frozen prediction function or refitting. The production default remains unchanged; use this explicit mode when prioritizing fewer harmful corrections. Model/code hashes, all candidate trials, provenance checks and the fresh evaluation manifest are saved alongside this report. No post-test retuning was performed.

Secondary risk intervals (new minus reference): mean positive added error [-0.261, -0.062] percentage point; regression fraction [-15.09, -0.90] percentage points. These use 14 connected workload clusters and were not used for selection.

Fresh within-workload/state repeat-time CV: median 0.095%, p95 0.707%.
