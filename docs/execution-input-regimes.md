# Input-sensitive execution fingerprint adapters

The execution fingerprint previously reused a SiLU timing across zero patterns,
and a MoE timing across routing distributions, when the observed launches were
identical. This opt-in extension adds a small input-work key **and a matching
profiling recipe**. A new hash cannot label an unrelated random-input timing.

Enable both checks before tracing, and keep them enabled through profiling:

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
export DOOLY_INPUT_REGIMES=1
python -m doolyprof.cli run \
  --model /path/to/real/checkpoint --out /path/to/new/run \
  --attention-backend FLASH_ATTN --flash-attn-version 2 \
  --max-seq-len 32 --max-batch-size 2 \
  --tracer-args '--load-format safetensors --batch-size 1 --max-tokens 1 --max-model-len 512 --kv-cache-memory-bytes 268435456'
```

The validated runtime is vLLM 0.17.1, PyTorch 2.10.0+cu128, A100 80GB PCIe,
TP1 without DP/EP. Capture rejects other runtimes/hardware and unsupported
input contracts. Real-weight tracing is required; the normal operation
profiler still uses its declared dummy-weight loading workflow. The new flag
is experimental and off by default. Existing v1/v2 namespaces remain unchanged.
The [targeted alias follow-up](execution-input-aliases.md) adds bounded SiLU
sharing and a validated active-expert footprint for large MoE workloads.
Input-aware records use execution-v3, retain their recipe through serialization
and database export, and cannot reuse legacy v1/v2 timings.

## What enters the key

### Native `_C::silu_and_mul`

The supported activation widths are 1536, 4864 and 8192, FP16 or BF16, with
1–512 physical rows. The added widths have held-out real-input validation; see
[the follow-up report](execution-input-regimes-heldout.md).
Only the activation half is summarized; zeroing the multiplier half alone does
not change this key. Inputs must be contiguous and finite, bounded by absolute
value 80, and normal at FP32 precision or zero. Unsupported values fail capture.

The native vec128 kernel assigns **eight adjacent values to each thread**, with
32 threads per warp. The summary records which of those eight division rounds
have any zero operand in a warp, then forms a normalized histogram of those
warp-path patterns. It contains no input values or exact zero positions.
A dense input typically needs one histogram entry. Row/warp permutations and
changes among ordinary nonzero values do not automatically fragment the key.

Zero fraction alone failed: equal zero fractions gave substantially different
costs for alternating columns versus whole zero rows. Scheduler padding is
also insufficient: the actual three-token/four-row SmolLM2 graph captures had
**nonzero** activation tails. The adapter observes inputs rather than assuming
that graph padding creates zeros.

Before timing, input generation reconstructs a representative zero-work pattern
and verifies its summary. Only the captured physical size is profiled. It does
not scale a zero mask to arbitrary sweep sizes. Existing input shapes, dtype,
strides, module state, precision, device work and geometry remain guarded.

### Native FP8 MARLIN `SharedFusedMoE` / `FusedMoE`

The supported MoE contract is the tested Qwen3 configuration: BF16 hidden width
2048, 128 local experts, top-k 8 and 32–512 physical rows. On A100 the FP8
checkpoint uses **weight-only MARLIN**, not native FP8 tensor-core GEMM.

Legacy keys add **total padded expert tiles**, with the backend's actual block-size
selection, expert count and top-k. New captures at 256–512 rows use four-tile
bins only when all experts are active. Partial-active routes retain exact tiles
and add a four-expert footprint bin (exact active count below 64 active experts).
See the [prospective evidence and scope](execution-input-aliases.md). It does not hash expert identities, exact
routing assignments, weights or the full expert-count vector. Exact local
counts are retained separately as a reconstruction recipe. Routes in the same validated work class can reuse a timing despite different
exact assignments.
The separate activated-experts profile-grid axis stays suppressed; the required
large-route footprint distinction is now recorded in the input-work key.

The profiler constructs distinct top-k expert assignments that exactly reproduce
the recorded expert counts. It preserves the native top-k router GPU work and
weights; the earlier forced-route shortcut bypassed that work. The forward
context selects the recorded layer, including later layers in vLLM's ordered
MoE dispatch. Unsupported expert parallelism is rejected. Exact captured rows
are profiled; routing distributions are not extrapolated to other token counts.

## Collection cost and scope

These are **diagnostic tracing adapters**, not serving-time instrumentation.
SiLU scans the activation half and MoE reduces existing router IDs into counts.
They require synchronous host reads during tracing. On the measured environment,
the original nine SiLU collector conditions took median wall times of **392–580 µs**
per capture, with 134–1,636-byte key descriptions. This cost must not be
described as free or as an inexpensive hook for every serving operation.
The follow-up adds a same-key dense fast path, with its separate overhead
measurements in [the held-out report](execution-input-regimes-heldout.md).

Summary collection is separately annotated. Its CPU operations and associated
GPU events are removed by CPU scope and launch-correlation identities before
execution extraction, including from enclosing module scopes. No device/CPU
timestamp-overlap matching is used. Recipes are prepared and verified before
timed calls. Input-aware profiling requires successful native graph capture;
it cannot silently write fallback event timings under the same key.

The finite validation below supports these adapters, not exact latency
certification for arbitrary data. It does not establish a general input policy,
SiLU widths beyond the three listed above, other quantizers/backends, other MoE layouts, native FP8 GEMM,
or asynchronous serving correctness. Rare inputs and untested routing/value
regimes can still require further evidence.

## Validation

Full results and checksums: [execution-input-regimes-validation.json](execution-input-regimes-validation.json).
Raw scripts, traces, samples and failed candidates are retained under
`/mnt/nfs/tchauhan/fingerprint-regime-study` and the corresponding local study.
Tests use the PR baseline plus these source changes, with file hashes recorded.

| Check | Result |
| --- | --- |
| Initial SiLU controls | 152 states, two dtypes, four physical sizes; zero fraction rejected |
| Final SiLU representative replay | 144 interleaved pairs; median absolute timing error **0.59%**, worst **5.60%**; numerical references pass |
| Actual graph-resident SiLU inputs | 48 records, actual capture sizes `[1,2,4,8]`; nine padded records have nonzero tails |
| MoE initial matrix | 180 states; 179 graph checks pass; the failed graph case is retained and excluded |
| Independent randomized MoE collision search | 161 graph checks pass; 51 tile-total classes; largest repeated-class timing spread **4.16%** |
| MoE count-reconstructed replay | 45/45 graph pairs pass; median absolute timing error **1.31%**, worst **5.11%** |
| SiLU normal workflow | 84 baseline rows; identical repeat reuses; actual zero-input intervention adds exactly **one SiLU row**; changed repeat and restored baseline reuse; old rows unchanged |
| MoE normal workflow | 102 timing rows, including 12 execution-v3 routing signatures; repeat adds zero timings and preserves old rows |
| Export / verification / import | Passes for both input-aware workflow databases |

For the selected balanced-versus-concentrated MoE controls with the same active
expert count, reusing the balanced timing gives 16.88% median error and up to
29.01% error. This is a controlled same-active-expert comparison, not a new
full-model DoolySim benchmark. The corrected replay errors above measure the
representative operation recipe, not whole-model accuracy.

Earlier SiLU candidates are explicitly rejected. Grouping 64 adjacent values
as a warp used the wrong lane mapping. A finer per-lane-count histogram was
also tested; the smaller zero-path summary was retained because it reproduced
the tested cost while avoiding unnecessary count/position distinctions.
Early sequential timer comparisons showed large clock transients; accepted
SiLU comparisons alternate paired native CUDA graphs, share warmup conditions
and retain all samples. These diagnostic timer findings do not silently change
the library's general timing protocol.

The adapters operate at physical operation inputs. They do not choose graph
capture sizes, infer simulator padding, rewrite previous timing tables or
recalibrate residual models. Future simulator integration must still use
`PaddingAwarePredictor`, actual dispatcher eligibility and explicit physical
rows, with sufficient new cache coverage. A single observed-probe timing is
not permission to train or extrapolate a full workload sweep.

The normal CLI checks and synthetic interventions are distinct. The zero-input
intervention changes model inputs through a test-local wrapper; it is not an
output-equivalent model transformation. Operation numerical checks compare the
native kernel against the appropriate changed-input reference. No model timing
from the diagnostic graph-input-copy capture is used as an accuracy label.

## CPU contracts

```bash
python -m pytest doolyprof/tests/input_regimes_test.py -q
```

Contracts cover schema v3 binding, preserved legacy namespaces, serialization,
actual SQLite reuse scheduling, same-work recipe equivalence, skew separation,
exact feasible top-k reconstruction, router-work preservation and restoration,
malformed evidence rejection, observed-size-only planning, diagnostic launch
removal, parent promotion and rejection of timer fallback. They are included in
execution-fingerprint CPU CI. Native shape/writer and routing suites are also
run in the vLLM environment.

The full execution-fingerprint CPU CI suite passes **154 tests**, including
15 new input-work contracts. A final native-graph-required smoke deletes and
re-measures both SiLU rows and all 12 MoE routing rows successfully.

The native-environment CPU writer/shape/routing suite passes 34 tests. A final
parser-only pass checks both actual SiLU traces and the real MoE trace after
deduplication; the recipe remains paired with its v3 fingerprint.
