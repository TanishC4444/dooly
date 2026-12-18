# Full-model RF in DoolySim

DoolySim now accepts `--full-model-rf` and applies the correction to the **whole
engine step**, rather than to a GPU component which subsequently receives CPU
overhead. Padding and native dispatcher eligibility remain mandatory.

```text
scheduler output
  -> recorded deployment's native vLLM dispatcher
  -> PaddingAwarePredictor + strict complete operation lookup
  -> full-model residual RF (or its bounded baseline fallback)
  -> engine step milliseconds, CPU already included
  -> scheduler/output state update and simulated clock
```

The output processor still runs to maintain real vLLM request bookkeeping. Its
measured CPU time is not added to the predicted engine-step total. The emulator's
`add_request()` wall time is also excluded: admission lies outside the recorded
`engine.step()` label. This is an explicit engine-step timing protocol; it does
not estimate tokenizer/network/admission latency. Nonzero `--cpu-overhead-ms` is
rejected in this mode. The same timing boundary applies when RF support checks
fall back to the padded baseline.

## Prepare a runtime bundle

Use the native scikit-learn environment that produced a trusted saved pickle.
A plain artifact returned by `fit_cached` needs no `--variant`; the historical
experiment's multi-model bundle uses `--variant full`.

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
python -m doolysim.full_model_runtime \
  --artifact /path/to/models.pkl --variant full \
  --db-path /path/to/training.db \
  --cache-dir /path/to/operation-cache \
  --output /path/to/runtime.pkl
```

Preparation requires the **exact original training records**, verified device
fingerprints, and original RF training-data identity. It replays every distinct
calibration state through both current padded lookups and vLLM's own dispatcher.
If a baseline prediction changes, preparation fails: recompute residuals and
retrain instead. If all predictions match exactly, a separate bundle binds the
unchanged forest to the new source/cache/inventory identity. Original artifacts,
measurements and provenance are untouched. A JSON companion records the original
artifact hash, old/new baseline identities and replay counts.

Loading checks that current source, tables and operation inventory still match.
This binding is an equivalence check over calibration support, not a proof of
arbitrary extrapolation accuracy. Test labels never enter preparation.

## Run the integrated simulator

For the audited deployment:

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
python -m doolysim.cli \
  --model Qwen/Qwen3-32B --model-path /path/to/checkpoint \
  --tp 2 --dtype bfloat16 --backend FLASHINFER \
  --max-model-len 16384 --max-num-seqs 256 \
  --max-num-batched-tokens 8192 --block-size 16 \
  --num-gpu-blocks-override 10000 \
  --db-path /path/to/training.db --cache-dir /path/to/operation-cache \
  --full-model-rf /path/to/runtime.pkl \
  --load-dataset /path/to/requests.jsonl \
  --export-batch-composition --batch-composition-output /path/to/steps.json
```

Default RF inference is bounded. Add `--rf-allow-extrapolation` to explicitly use
the frozen forest outside learned feature/token bounds. This preserves padding
and identity checks; it does not establish accuracy on an arbitrary deployment.
The audited raw forest's better score does not mean all future states improve.

This adapter supports Qwen3-32B / FlashInfer / vLLM 0.17.1 with the recorded
synchronous execution protocol, fixed generation lengths, and matching KV/scheduler
capacity. Async, preemption, LoRA, speculation, DP/EP and prefix caching are outside
scope and rejected. Main requirements' newer vLLM version needs a separately
verified adapter. The CPU emulator uses dummy weights; the calibration labels and
execution evidence came from real weights on the recorded physical GPUs.

The existing API remains available. For direct DoolySim use, set
`full_model_rf='/path/to/runtime.pkl', cpu_overhead=0`. Standard wall-clock request
arrivals are supported. To reproduce a calibration workload's step-based arrivals,
pass `arrival_steps={request_id: zero_based_step, ...}` to `run`; every request must
be included. This is an explicitly different arrival protocol, never a TTFT test
against an asynchronous wall-clock workload.

Each step records scheduler state, eligibility, dispatcher mode, selected physical
rows, baseline/corrected milliseconds and `additional_cpu_ms=0`. Batch JSON gets a
metadata companion with source/commit identity, deployment, flags and RF binding;
vLLM-format JSON includes timing metadata too. Operator attribution is not modified
by a total-step residual; its execution-row map remains the padded policy's map.

## Validation

See `full-model-rf-integration-results.json` for the completed CPU scheduler replay,
whole-workload error comparison, accounting guard and test results. These reuse
saved clean GPU measurements; they are implementation validation and a post-hoc
workload analysis, not a newly collected untouched test or paper TTFT/TPOT result.
