# Clean full-model calibration

DoolyProf can collect full-model calibration alongside its operation profiles.
The two datasets stay separate: an operation timing is not a full-model residual.
This is opt-in because clean calibration loads the real checkpoint and needs every
real tensor-parallel GPU. The normal tracer's dummy weights and emulated TP are
not valid full-model timing labels.

```
Real model, separate diagnostic pass -> device fingerprints and actual dispatch
Real model, warmed untraced pass     -> scheduler state + clean step milliseconds
Padded DoolySim, CPU replay          -> predicted milliseconds
SQLite residual record              -> actual - predicted, log(actual / predicted)
Cached full-model RF, CPU            -> optional correction of future step totals
```

## Run

Prepare the operation prediction CSV cache with the existing estimator first.
Use an existing profile database/cache covering the calibration shapes; missing
components or invalid timings stop residual creation instead of scoring a fallback.

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
python -m doolyprof.cli calibrate \
  --config examples/full-model-calibration.json \
  --db /path/to/profile.db --cache-dir /path/to/operation-cache \
  --out /path/to/calibration --rf-cache /path/to/residual-rf-cache
```

The example is for the audited Qwen3-32B BF16/TP2/FlashInfer deployment. Set its
checkpoint to the real local safetensors directory or pinned Hugging Face model.
The listed padding operation keys are **deployment-specific audited keys**, not
a generic list to copy into another model. Capture sizes are read from the actual
engine, and eligibility/physical rows come from its dispatcher. This release does
not discover or guess an arbitrary model's padding policy.

The serving adapter currently supports vLLM **0.17.1 / FlashInfer**, real safetensors, ordinary
single-token decode, real TP, without DP/EP, LoRA, speculative decoding, prefix
caching or asynchronous scheduling. Other runtimes need a verified adapter;
unsupported arguments/versions fail explicitly. Local trained weight shards are
SHA256 hashed; remote checkpoints record their resolved revision. Deployment
records include package versions, physical GPU UUIDs, topology and actual engine
settings. Checkpoint hashing happens outside timed steps.

Workloads use integer `arrival_step` rather than wall-clock arrivals, making the
probe and clean pass reproduce the same scheduler states. Each request supplies
`prompt_tokens` (or explicit `token_ids`), `output_tokens`, and optional
`arrival_step`. EOS is ignored for fixed output counts. Prompts are synthetic
unless token IDs are supplied; model weights are real. Each clean scheduler state
must have matching diagnostic evidence from **all TP ranks**. The whole diagnostic
workload is profiled, including warmups to prime CUPTI; individual fingerprints
cover the worker model forward, while sampling/output handling remains in the
clean engine-step time and follows the recorded fixed sampling protocol; no profiler runs during
clean measurements. Synchronous engine-step wall time includes scheduling,
worker dispatch and ordinary output handling. It is not a throughput/ITL label.

To append this stage to a regular profiling job:

```bash
python -m doolyprof.cli run --model Qwen/Qwen3-32B --tp 2 \
  --dtype bfloat16 --attention-backend FLASHINFER --out /path/to/profile \
  --calibration-config examples/full-model-calibration.json \
  --calibration-cache-dir /path/to/operation-cache \
  --residual-rf-cache /path/to/residual-rf-cache
```

Use `calibrate` after building a new operation cache; an ordinary `run` does not
silently train or replace operation prediction tables. `run-many` does not collect
full-model calibration: it retains its existing single-GPU profiling workflow.

## What is saved

- `full_model_measurements`: immutable content-addressed records containing clean
  actual time, scheduler state, physical rows, capture sizes, flags, deployment,
  real-weight identity and separate actual device execution evidence.
- `full_model_residuals`: indexed by measurement and **baseline identity**, with
  padded prediction, signed residual milliseconds, and log correction ratio.
- `clean-steps.jsonl`: portable clean records usable for CPU-only replay.
- `residuals.json`: baseline IDs and RF cache/validation summaries.
- `probes/`: diagnostic traces; their timings never become accuracy labels.

`dooly export` / `import` / `verify` include `calibration/records.jsonl`, preserving
raw observations and every residual baseline version. Old operation profiles are
not relabeled fingerprinted. No checkpoint, trained RF pickle or raw trace is
silently exported with this file; the device fingerprints themselves are stored
in each record. Original trace file paths are provenance references.

## Reuse without another model run

After changing the simulator or operation prediction tables, recompute residuals
from existing clean records on CPU:

```bash
python -m doolyprof.cli residuals \
  --db /path/to/profile.db --cache-dir /path/to/new-operation-cache \
  --steps /path/to/calibration/clean-steps.jsonl \
  --rf-cache /path/to/residual-rf-cache
```

Omit `--steps` to use measurements already in the database (including imported
ones). If it contains multiple deployments, select the printed
`--deployment-key`; unrelated deployments are never silently pooled.

This preserves historical residuals under their original baseline ID. Timing
measurements are reusable only for the execution/deployment they actually record.
A new checkpoint, GPU group, backend or execution policy needs compatible evidence;
this command does not make old GPU timings valid for a changed execution.

## RF consumption

`doolysim.full_model_rf.fit_cached(connection, baseline_id, cache_dir)` trains or
loads a full-model correction. A data/settings identity makes an unchanged cache
quick to reuse without reparsing all execution evidence. The first training pass
fits separate prefill/mixed/decode forests to `log(actual / padded prediction)`.
Repeated states are aggregated, and workload holdouts exclude all matching
training states. Hyperparameters are selected using those holdouts. A phase is
enabled only if validation beats the padded baseline; insufficient calibration
keeps that phase disabled. Requests outside validated token/feature bounds use the
padded baseline. Finite validation is not a guarantee for every combination in
those bounds, tails, cross-model transfer or extrapolation to larger sizes.

The experimental 0.82% trained artifact is not installed by this feature, and its
accuracy is not promised for newly collected datasets. Validation/training costs
occur during preparation; inference uses the cached forest on CPU.

```python
from doolysim.full_model_rf import FullModelResidualPredictor

# padded is the existing PaddingAwarePredictor, constructed with verified keys,
# actual capture sizes and the same baseline used to compute current_baseline_id.
corrected = FullModelResidualPredictor(padded, artifact, current_baseline_id)
ms = corrected.estimate_step_latency(scheduler_output, eligible=dispatcher_eligible)
```

The low-level wrapper is explicit. The integrated simulator path is now available
through `--full-model-rf`; see [full-step integration](full-model-rf-integration.md).
Baseline logging/breakdowns must continue receiving the padding policy's same
`execution_rows`; the residual is a correction of the total, not an attribution
to individual operations. No clock scaling or same-run GPU telemetry is required.

## Validated default and explicit extrapolation

Algorithm version 2 scores validation with the actual inference fallback policy:
fold training feature bounds determine whether a held-out correction is applied;
shared states get one vote, and a phase needs four supported held-out states.
This replaces version 1's overly optimistic validation of unguarded predictions.

The default remains bounded. To use the learned ratio outside calibration bounds,
set `allow_extrapolation=True` when constructing `FullModelResidualPredictor`, or
when calling `correct`. Padding policy/baseline identity checks remain mandatory,
and a phase without a validated fitted model still uses the baseline. The option
allows extrapolation of all learned features, not only scheduled-token count.
It does not infer a new GPU deployment policy or run a GPU query.

This option exposes the exact frozen computation evaluated as the predefined
raw-RF diagnostic in the rigorous test. The API option was added afterward and
checked against those saved predictions without retraining. Its diagnostic
accuracy must remain separate from the prespecified default-policy score.
See [rigorous test summary](full-model-rf-rigor.md).

The inference facade also checks that every required baseline component is
queried with finite, positive cached latency. Missing profiles cannot be hidden
by a simulator fallback, including in extrapolation mode. Future inference needs
no actual timing or new device trace; those are required when recording the
calibration observations, not when predicting an unseen workload.


## Selective correction (algorithm version 3)

New RF caches fit a phase-specific correction policy from workload-held-out
training predictions. It uses `z = log(actual / padded baseline)` as before,
then predicts `baseline * exp(alpha * sign(z) * max(abs(z) - deadband, 0))`.
Here `z` at inference is the forest estimate, never the unknown actual runtime.
An unchanged policy has alpha 1 and deadband 0. Weak estimates can become zero;
larger corrections keep their direction and are shrunk toward the baseline.

Selection gives each scheduler state one vote even when it occurs in multiple
validation folds. Only phases whose mean harmful correction cost exceeds 25%
of their net validation gain are eligible for shrinkage. Among candidates within
0.01 percentage point of the original held-out MAPE, choose the least mean
positive added error, then fewer regressing states, then lower MAPE. This keeps
high-signal phases unchanged. The settings/cache identity invalidates version-2
caches; existing artifacts without a policy retain their original predictions.

The policy applies in bounded and explicit extrapolation modes. All padding,
execution-evidence, baseline identity and strict operation-cache contracts stay
in effect. It uses no new GPU runtime or same-run timing label. This reduces
empirical regressions; it cannot guarantee every unseen step improves. See
[selective RF follow-up](full-model-rf-selectivity.md) for results and the fact
that the original test set was reused for development, rather than being a fresh
independent validation set.

For the additional accuracy-model search and an explanation of observation-weighted versus equal-phase sub-1% scores, see the [accuracy follow-up](full-model-rf-accuracy-followup.md). The training-selected candidates did not improve the historical replay, so the existing selective RF remains unchanged.

The [fresh final accuracy cycle](full-model-rf-final-cycle.md) tests broader configurations after targeted calibration and size-based validation. It reports the recommended reference RF, rejected candidate, regression failures and the distinction between bounded and explicit extrapolation modes.

The [empirical uncertainty follow-up](full-model-rf-uncertainty.md) adds local error/support checks around a frozen RF and validates them on untouched configurations. It reduced regression frequency and harm in that sample, with only a modest, statistically unresolved mean-accuracy improvement. The explicit adapter and artifacts retain the original padded-baseline identity.

The [further regression investigation](full-model-rf-envelope.md) tested workload-diverse, bounded corrections. Although it proved a no-new-baseline-harm contract, both fresh candidates lost average accuracy, so neither was promoted and the prior uncertainty model remains unchanged.
