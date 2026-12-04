# Experimental execution fingerprint

This optional guard detects changes in device work observed inside an operation's
timed boundary. The first regression is the extra RoPE table conversion observed
in vLLM 0.20.2. There are no RoPE names, version checks or dtype guesses in the
fingerprint extractor.

## Included and excluded

Included: full attributed device-kernel symbols (preserving dtype templates),
device memcpy/memset names and exposed byte counts, event multiplicity and order
within each device stream, and the exact recorded probe inputs (shapes, dtypes,
scalar values; strides when the trace explicitly provides them). Streams are
compared as a multiset of sequences, so arbitrary stream IDs and scheduling
between independent streams do not fragment identity.

Excluded: CPU wrapper names, Python bookkeeping, enclosing model/module names,
timestamps/durations, memory addresses, process/thread/correlation/stream IDs,
launch grid/block geometry, and version strings. CPU ancestry/External IDs are
used only to attribute device work. Untainted casts/copies are included when
their device launches descend from the timed anchor. Unrelated siblings outside
that boundary are excluded. Compile scopes use the containing MODULE when that
is what the profiler replays, including copy work around the compiled region.

Nested CPU op details remain in the original trace for diagnosis; they are not
hashed because they can change due to instrumentation without changing device
work. A conversion with an observable device launch changes this fingerprint
even if its CPU op is opaque.

## Enable

Set `DOOLY_EXECUTION_FINGERPRINT=1` before running the profiler, or pass
`--execution-fingerprint` to `python -m doolyprof.run.run-profiler`. With the
normal `dooly run` wrapper, pass the flag using its `--profiler-args` option.
The environment variable is inherited by spawned resolvers. The default stays
off; existing signatures and reuse behavior are unchanged in that mode.

The guard is added both before trace deduplication and in the final signature.
Its full description is retained in `ModuleInfo` JSON and `signature_json`;
the hash covers the description, including probe metadata. Strict records use
a new signature namespace: old measurements cannot authorize strict reuse.
Missing attributed device evidence raises an error instead of hashing an empty
list. Separate collective communication profiling is unchanged.

Different device work or recorded probe -> schedule a new sweep. Matching
fingerprint -> continue through existing compatibility checks; the upstream
device/engine segregation remains in force. This first implementation gates the
whole operation sweep using its trace probe, rather than reworking the database
into per-workload execution records. That is conservative: different trace
workloads or harmless kernel-symbol changes can cause extra profiling.

## Regression matrix

| Panel | Cases | Expected outcome |
|---|---:|---|
| Existing RoPE traces | 2 versions x 2 cache dtypes x 2 capacities x 2 token counts x 3 processes = 48 | Same-case fingerprints stable; old/new BF16 paths differ |
| General controls | linear/layer_norm/silu x 2 token counts x baseline/outside noise/extra cast/extra copy x 3 processes = 72 | Outside noise retains fingerprint; in-boundary casts/copies change it |
| CPU regression suite | 18 tests | Attribution, transfers, precision symbols, order/counts, noise, serialization, dedup and actual DB scheduling |

The RoPE report runs the real `ModuleComparator.prune_overlaps` against a
temporary SQLite database with *identical* engine/device labels. Thus a pass
demonstrates the execution guard, not the already-existing engine-version gate.
This schedules measurements; it does not claim the new measurements completed.
The legacy semantic signature is intentionally held constant to isolate the
guard. Hardware/engine compatibility checks must never be bypassed in production.

On mew, in a new checkout (no installation or environment changes required):

```bash
git clone --branch execution-fingerprint https://github.com/TanishC4444/dooly.git "$HOME/dooly-execution-fingerprint"
cd "$HOME/dooly-execution-fingerprint"
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"

"$DOOLY_PY" -m unittest doolyprof.tests.execution_fingerprint_test -v

"$DOOLY_PY" doolyprof/tests/execution_matrix.py rope \
  --results /home/tchauhan/dooly-rope-check/results-20261204-192456 \
  --out "$HOME/dooly-rope-check/fingerprint-validation"

# Choose an idle GPU. This panel uses small synthetic tensors and no model.
CUDA_VISIBLE_DEVICES=0 "$DOOLY_PY" doolyprof/tests/execution_matrix.py controls \
  --python "$DOOLY_PY" \
  --out "$HOME/dooly-rope-check/general-controls"
```

Each panel writes `report.md`, `report.json`, and inspectable fingerprint records.
Any failed extraction, missing case, unstable fingerprint, or wrong scheduling
decision makes the panel exit nonzero. The controls retain the GPU traces.
No GPU is needed for the CPU suite or analyzing the existing RoPE traces; those
commands need a compatible Python/PyTorch installation only.

## Limits and rollout

- Use repeated, warmed-up calls. The guard does not perform additional warm-up
  or automatically prove stability of arbitrary existing model traces. The
  matrix checks stability in independent processes before rollout.
- Evidence covers attributed events only. Uncorrelated/absent device events,
  opaque kernels, or work missing from a trace cannot be reconstructed by a
  fingerprint. Main parser attribution uses its existing External-id linkage;
  the offline matrix also supports runtime correlation fallback. Single-process
  traces avoid cross-process External-id ambiguity.
- Identical symbols can conceal changed compiled code. This is not a binary
  identity check or a performance-equivalence proof. Inter-stream dependencies
  and arithmetic/accumulation precision inside kernels are not inferred.
- Probe data values, execution modes and layouts absent from a trace are not
  invented. Exact recorded metadata is not proof of identical complete inputs.
  A probe does not cover every workload-dependent branch in a sweep.
- Strict mode is not yet an end-to-end simulator compatibility guarantee. It
  should remain opt-in until profile export/import and downstream consumers of
  additional signature fields have been validated.
