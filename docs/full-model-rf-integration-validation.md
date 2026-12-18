# Integrated full-model RF validation

DoolySim now applies the residual RF to the complete synchronized engine step.
It keeps physical-row padding and execution fingerprints, uses vLLM's native
dispatcher, and does not add emulator CPU time to an already calibrated total.

| Complete workload MAPE | Error | Workloads worse than padded baseline |
|---|---:|---:|
| Padded DoolySim | 8.4269% | — |
| Integrated RF, bounded default | 2.5846% | 0 / 34 |
| Integrated RF, explicit extrapolation | **1.2223%** | **0 / 34** |

This is about **85.5% less mean error** with explicit extrapolation. Each workload
gets equal weight, and its actual total is the median of three clean repetitions.
We ran DoolySim's real CPU scheduler, request bookkeeping, and fixed-length output
handling against 34 saved full-model workloads, including mixed/staggered arrivals.
Two of the original 36 workloads were excluded entirely because a scheduler state
overlapped calibration. All steps of each retained workload were included.
Step-based arrivals reproduce the GPU collector's protocol; these results do not
claim asynchronous serving TTFT/TPOT or request-admission accuracy.

Both RF modes reproduced their saved reference predictions exactly for all
235 scheduled steps per mode (470 checks). State, dispatcher eligibility and
physical rows also matched every step. All expected request/token counts completed.
The model forest was not retrained or selected using these test labels. This is a
post-hoc integration validation using existing held-out measurements, not a newly
collected untouched test. Individual states can still regress even though every
complete workload improved here.

The simultaneous fixed-batch subset separately reproduced the earlier result:
21 workloads, baseline 8.6485%, bounded RF 2.4553%, extrapolating RF 1.3562%, with
no regressing workload. It is a subset of the 34, not another independent test.

## CPU accounting and safety

The clean label is the real engine.step() elapsed time, including scheduling,
worker dispatch, GPU synchronization, sampling and ordinary output processing.
The integrated result replaces that total, including RF fallback states.
Output processing still executes for correctness, but its CPU wall time is not
added again. Emulator request-admission time is outside the label and excluded.
We deliberately returned **10,000 ms per call** from admission/output timing
hooks while retaining their actual state updates. All 470 predictions stayed
unchanged: the double-counting check passed.

Bundle preparation verified exact training-data identity, all 556 fingerprinted
calibration records, 175 distinct current padded predictions, and native dispatcher
replay. Maximum baseline difference was zero. It saved a separate source-bound
bundle and left the original artifact and measurements unchanged. Source/cache/
inventory drift, missing evidence, wrong capacity, incompatible async scheduling,
preemption and unsupported runtime/features fail explicitly. No new GPU runs were
needed, and CUDA remained uninitialized during validation.

The actual CLI completed a separate one-request/four-token smoke and exported
step timing and deployment metadata. Focused tests passed 41 tests/26 subtests;
the final full suite passed **331 tests and 154 subtests** in 132.51 seconds.
Current supported adapter: Qwen3-32B BF16, TP2, A100 calibration, FlashInfer,
vLLM 0.17.1. This does not certify the newer requirements stack.

Prediction CPU cost, including strict padded lookup, native dispatch and RF:
median **26.99 ms** over 470 calls, maximum 40.16 ms on this run. These are
computation costs for simulation, not extra milliseconds charged to the predicted
model execution.

## Reproduce

See the repository [integration instructions](full-model-rf-integration.md).
The checked bundle/source and logs are on shared storage:
`/mnt/nfs/tchauhan/dooly-rf-integration`. Use the recorded native environment:

```bash
ssh mew1 'cd /mnt/nfs/tchauhan/dooly-rf-integration/source && DOOLY_EXECUTION_FINGERPRINT=1 CUDA_VISIBLE_DEVICES="" /mnt/nfs/tchauhan/dooly-clock-rf-20261217/env/bin/python /mnt/nfs/tchauhan/dooly-rf-integration/validate.py'
```

Add `--full-model-rf /mnt/nfs/tchauhan/dooly-rf-integration/runtime.pkl` and
`--rf-allow-extrapolation` to the documented simulator command for the accuracy
mode in the final row. Keep the recorded model, KV block capacity, scheduler
settings, database, operation tables and source snapshot. The bounded default is
also validated, with the different score shown above.

Local evidence: RESULTS.json, VALIDATION.json, MANIFEST.json, runtime.json,
runtime.pkl, CLI exports and tests under `rf-integration`. These include the
original artifact hash, current source-tree identity and baseline binding.
