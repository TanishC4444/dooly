# Rigorous full-model residual RF validation

Completed December 17, 2026. The residual RF substantially improves this deployment, but the test does not establish universal 0.8% accuracy.

| Step type | Padded DoolySim | Default bounded RF | Same RF, extrapolation allowed |
|---|---:|---:|---:|
| Prefill | 10.59% | 2.95% | 1.81% |
| Mixed | 14.66% | 5.84% | 3.19% |
| Decode | 0.72% | 0.56% | 0.55% |
| **Equal weight per phase** | **8.66%** | **3.12%** | **1.85%** |

Lower MAPE is better. These are full-model engine-step errors, not individual operation errors or request-level throughput/TTFT/ITL errors. Each scheduler state is scored once using median clean actual time; the primary score gives the three phases equal weight. Observation-weighted scores are 3.00%, 1.13%, and 0.88%, respectively. Decode dominates that aggregate, which is why it is not the headline metric. Do not combine the 8.66% phase-balanced baseline with the 0.88% observation-weighted RF result.

## What made the test rigorous

- Trained on 45 workload configurations, 556 clean observations and 175 distinct scheduler states. Froze all models before collecting test labels.
- Tested 36 separate workloads with three clean repetitions. Excluded six exact calibration-state overlaps, leaving 750 observations and 168 independent scheduler states.
- Used real Qwen3-32B weights, BF16, TP2, A100, vLLM 0.17.1 and FlashInfer. Physical-row padding, actual capture sizes, dispatcher eligibility and execution fingerprints from both ranks were mandatory. Traced timings never became labels.
- Reused the existing checkpoint and operation tables. The earlier native smoke dataset was too small for rigorous fitting, so separate calibration/test clean runs were collected. Historical operator tables keep their original provenance.
- Compared the RF with scalar ratios, Ridge, smaller calibration subsets and the previous frozen 0.82% artifact. Training labels alone fit all models. No test-time fitting, hyperparameter selection or clock adjustment occurred.
- Recorded source, flags, scheduler state, physical rows, cache/weight hashes and frozen model identities. All original frozen model/source/cache integrity checks passed. CPU scoring did not initialize CUDA.

Default RF improvement was 5.54 percentage points, with a workload-component bootstrap 95% interval of 4.69–6.38 points. Workloads sharing exact states were clustered together (24 connected clusters); this estimates uncertainty within the tested deployment, not across GPUs or models.

## Larger unseen sizes and reuse

Full-model calibration stopped at 4,096 scheduled tokens. At larger held-out steps (4,608, 6,144 and 7,168 tokens), there were five distinct states and 15 observations. Their state MAPE fell from 6.24% to 0.72% with the frozen RF allowed outside its calibration bounds. Default RF fell back to baseline for all five. Across all 15 states above 2,048 tokens, baseline/default/extrapolation MAPEs were 7.18%/4.67%/0.71%.

This supports reuse of full-model residuals at larger scheduled sizes within this deployment. It is a small extrapolation sample: dense operator profiles already cover token rows through 8,192, with prediction tables through 16,384. The experiment does not show that neither operation profiling nor full-model calibration is needed at arbitrary new sizes.

The `allow_extrapolation=True` API was added after the primary test to expose its predefined frozen raw-RF diagnostic. It skips learned token and feature bounds, while retaining baseline identity, positive timings and padding checks. It does not enable phases without a validated model. It matched all 756 saved default and diagnostic correction outputs exactly without retraining or initializing CUDA. This equivalence check is separate from independent accuracy validation; default behavior remains bounded.

## Regressions and competing explanations

Default RF improved mean error in 31 of 36 workloads; five were unchanged. At finer resolution, 30 of 168 states worsened, including two by more than 0.5 percentage point. Worst added state error was 1.17 points. It is not a guarantee that every step improves.

Default RF beat scalar and Ridge controls when they used the same support/fallback mask; paired improvement intervals excluded zero. Unrestricted Ridge reached 2.83% phase-balanced error versus default RF's 3.12%, because it continued correcting cases where default RF fell back. The same RF without bounds reached 1.85%. Restricting calibration to 25% or 50% of workloads left mixed correction disabled and gave 6.74% and 6.23%; broad coverage matters.

Additional phase-by-graph scalar and affine controls were examined after viewing primary results, fitting only training labels. Their phase-balanced MAPEs were 3.58% and 3.02%, versus 1.85% for the raw RF. These controls are exploratory and must not be presented as prespecified confirmatory comparisons.

The historical 0.82% model scored 11.25% phase-balanced error on this new test. It had different physical GPUs, coverage and timing protocol, so this is an unmatched transfer diagnostic. It demonstrates that reusing that artifact unchanged is unsafe; it does not isolate which deployment difference caused the degradation.

## Implementation validation and cost

Before freezing models, validation was corrected to score the deployed fallback behavior, count each shared state once and require at least four supported validation states before enabling a phase. Algorithm version 2 invalidates older caches. This resolved an overly optimistic validation/inference mismatch.

The final inference facade also rejects missing/nonpositive operation-cache components instead of silently correcting a fallback. Future predictions need scheduler state and the calibrated deployment policy, without a fresh GPU trace or measured latency. Numerical API replay uses a separate source copy and never replaces the original frozen experiment source. The final facade matched all 18 checked default/extrapolation predictions across nine representative states exactly, and rejected invalid baseline lookups in both modes; CUDA remained uninitialized.

The focused calibration, CLI, profile, padding and fingerprint suite passed all 63 tests with `DOOLY_EXECUTION_FINGERPRINT=1`. Active RF correction cost was about 24 ms per CPU query and cached model preparation about 35 ms in this environment; no CPU optimization was attempted.

Calibration collection took approximately 415 seconds including startup, checkpoint hashing, diagnostics and warmups; test collection took 481 seconds. There were 90 clean training and 108 clean test workload runs, plus 81 diagnostic passes and 558 warmup executions. Calibration subsets estimate data requirements, not measured proportional collection savings. GPU collection is finished and owned GPU processes were released.

## Meaning of the result

This is strong evidence that predictable full-model residual structure can improve DoolySim without rerunning the real model for every predicted workload. Calling it groundbreaking requires comparisons against existing calibration methods, multiple models/hardware/deployments and equal profiling budgets. This single-deployment result establishes neither general 0.8% accuracy nor cross-model reuse, production tails or complete request-level simulator accuracy.

Machine-readable scores, model hashes, per-state predictions, regression audit and protocol live alongside this report. The compact repository summary is `full-model-rf-rigor-results.json`; the experiment directory is `/mnt/nfs/tchauhan/dooly-rf-rigor-20261217` on mew0. Use its native scikit-learn 1.7.2 environment for the frozen pickle, rather than a different local sklearn version.
