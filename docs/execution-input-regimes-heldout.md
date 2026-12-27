# Held-out inputs, real padded execution, and targeted collector changes

This follow-up starts from `6e5e94e73708fc2c9246b3bae66cc6cd8e3b2854`.
It preserves the existing SiLU/MARLIN work keys, replay recipes and execution-v3
namespace. Only the SiLU observer and its validated-width capture guard change;
there is no scheduler, generic fingerprint, database, timer, padding-policy or
simulator change. New CPU contracts and this evidence accompany those changes.

## Accepted changes

- `_C::silu_and_mul`: the observer checks value validity and zero presence in one
  bounded host read. Dense activations skip histogram construction and return
  **exactly the previous record**, including its physical-size recipe. Inputs
  with zeros retain the existing eight-component warp-path histogram. Full
  records match the baseline on all 198 real held-out captures and 90 additional
  dtype/size/pattern conditions; invalid-value rejection also agrees.
- The tracer accepts activation widths **4864 and 8192**, in addition to 1536,
  after native real-input replay and normal CLI checks. Combined input widths
  are twice those values. All other runtime, hardware, shape and value guards
  remain. This is bounded coverage, not support for arbitrary SiLU backends.
- `SharedFusedMoE` / `FusedMoE`: **no new key or guard change**. Total padded
  expert tiles remain the key; exact expert counts remain only a replay recipe.
  The new evidence does not justify coarser routing buckets.

Existing supported records acquire no new hash or forced cache invalidation.
The input-work flag remains experimental and off by default.

## What ran

The environment was vLLM 0.17.1, PyTorch 2.10.0+cu128, TP1, A100 80GB PCIe
GPU2 (`GPU-3182996e-937c-617d-ffd4-394d08d6ad60`), with both
`DOOLY_EXECUTION_FINGERPRINT=1` and `DOOLY_INPUT_REGIMES=1` throughout.
Checkpoint shard checksums, source hashes and raw-artifact hashes are in
[the machine-readable report](execution-input-regimes-heldout.json).

The three held-out dense models were SmolLM2-1.7B-Instruct,
OLMo-2-0425-1B-Instruct and Qwen2.5-0.5B-Instruct-AWQ. The AWQ model was
previously used for linear tests, but not this SiLU validation. Qwen3-30B-A3B-FP8
was tested on new prompts and layers 5/19/41; it is **the same MoE checkpoint**
as before, not cross-model MoE validation. On A100 its FP8 weights use MARLIN.
Natural held-out captures use BF16 activations. FP16 is covered by the separate
native component-mask and collector controls, not a new FP16 checkpoint run.

Actual runtime graph capture sizes were `[1,2,4,8,16,24,32]`, with actual mode
`FULL_DECODE_ONLY`, compilation mode `NONE`, synchronous scheduling, no prefix
cache, maximum 17 requests, 512 batched tokens and model length 512. Dispatch
mode, eligibility, scheduler state and physical rows are saved per record.
The 14 observed physical sizes span 1–512. Each model contributed 66 natural
records, including **21 actual padded decode records**. Diagnostic graph-resident
clones captured trained activations/routes in three layers, across unseen text,
code, multilingual and mixed-arrival workloads. Clean runs reproduced every
captured generated token on both unquantized dense models.

The operation timings replay those actual physical sizes in independent,
interleaved native CUDA graphs, with numerical references. They exclude the
input-summary and clone work. Synthetic stress controls on captured tensors are
labeled separately. These are operation tests, not new full-model prediction
accuracy, RF calibration or asynchronous-serving results. No simulator padding
policy is inferred from the isolated measurements.

## Accuracy and reuse

Absolute errors compare the observed input's operation latency with its
reconstructed profiling recipe. Thresholds are reported at both 5% and 10%.

| Model / native operation | Pairs | Median error | Maximum | >5% / >10% |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-1.7B / SiLU | 234 | 0.44% | 7.17% | 3 / 0 |
| OLMo-2-1B / SiLU | 234 | 0.41% | 7.31% | 2 / 0 |
| Qwen2.5-AWQ / SiLU | 234 | 0.36% | 7.14% | 2 / 0 |
| Qwen3 FP8 MARLIN MoE | 66 | 0.23% | 1.76% | 0 / 0 |

All **768 numerical/graph pairs pass**. All seven >5% SiLU recipe misses come
from synthetic 1%-zero masks. Natural SiLU maximum errors are 3.06%, 2.14% and
2.87% respectively. All 198 natural activation captures use the dense zero-path
key, including padded records: graph padding does not imply zero activation
tails. This natural dataset therefore does not demonstrate a SiLU input-work
accuracy gain; it demonstrates safe dense reuse and motivates its cheaper
collection path. The stress controls still demonstrate why the adapter exists.

The cache audit runs the actual `ModuleComparator.prune_overlaps` and SQLite
coverage logic with captured native execution evidence and measured recipe
timings. It is a CPU audit of GPU data, not 768 normal CLI launches.

| Audit sequence | New profiles | Reuses | Cached error >5% / >10% |
| --- | ---: | ---: | ---: |
| Natural SiLU only, 198 observations | 28 | 170 | 0 / 0 |
| SiLU including stress controls, 702 observations | 140 | 562 | 2 / 0 |
| Native MoE, including exploratory small-row cases, 66 observations | 52 | 14 | 1 / 0 |

Of those MoE observations, **27 are within the production 32–512-row guard**;
all 27 request a profile in this natural-data sequence, so it contains no
within-guard MoE cache-hit accuracy sample. Repeat reuse is checked separately
by the normal CLI gate. The other 39 observations explore smaller rows.

Matched interleaved MoE recipe errors remain below 1.8%; the separate cached
measurement has one **7.32%** discrepancy at **17 rows**, outside the production
capture guard. Cached timings include clock/cache and
measurement variation, so they are retained as possible incorrect reuse rather
than explained away or equated with a proven hash collision.

A first-profile counterfactual that removes only the input-work key produces
378 SiLU cached errors above 5% (all stress cases) and 26 MoE errors above 5%.
The input-aware decisions avoid 371 and 25 of those cases respectively at that
threshold. Only **five** of the 25 MoE avoided errors are inside the production
32–512-row capture guard; the others belong to the exploratory small-row study.
These order-dependent operation-cache comparisons are not model-level
accuracy improvements.

There is still conservative extra profiling. In 23 of the 52 MoE new-profile
decisions, a prior different key has observed cost within 5%; 31 are within 10%.
Within the production MoE row guard, the counts are 13/27 and 16/27.
For SiLU with stress controls the counts are 81/140 and 90/140, but natural SiLU
has none. Similar measured cost is a candidate for future equivalence testing,
not sufficient evidence to merge the keys.

## Rejected attempts to reduce profiling

Both candidates preserve numerical operation correctness but weaken timing
representation on the two width-8192 held-out models:

| SiLU summary | SmolLM2 >5% misses | OLMo >5% misses | AWQ >5% misses |
| --- | ---: | ---: | ---: |
| Existing component-path histogram | 3 | 2 | 2 |
| Number of present components only | 16 | 16 | 1 |
| Counts of occupied packed pairs | 6 | 6 | 3 |

Each cell is out of 234 interleaved comparisons. Maximum candidate errors reach
8.74%; none exceed 10%. A separate exhaustive component-mask screen did not
predict the sparse-mask failures, which is why held-out recipe replay matters.
Neither candidate is shipped. Removing component positions just to reduce hashes
would trade profiling work for less accurate representative timings.

## Overhead and workflow limits

The collector is tracing instrumentation with synchronous device-to-host reads;
it is not enabled on each ordinary serving call. The new dense fast path keeps
hash semantics unchanged. In the initial 90-condition interleaved collector
benchmark, median dense cost falls from **432 to 231 microseconds** (median
paired reduction **46.3%**). Sparse and tail-zero cases have median increases of
2.3% and 2.7%; condition outliers reach 32.1% and 18.0%, and all samples are
retained. MoE count collection costs approximately **122–132 microseconds**
over the observed physical sizes; this implementation is unchanged.

An independent repeat explicitly removes accidental zeros from the dense
control inputs. It confirms **46.4%** median paired reduction (**410 → 220 µs**)
across 30 dense conditions; all 30 improve. Sparse/tail median increases are
2.7%/3.2%, with maximum condition increases 4.1%/4.7%. It repeats all 90
record-equality checks, 12 domain checks and 198 natural-input comparisons.

Clean, uninstrumented serving controls use eight interleaved flag-off/on pairs
per workload. Median total-time differences range from −0.37% to +0.57%; all
outputs match. An OLMo mixed-workload pair has a +47.0% wall-time outlier, retained
in the raw data. These controls show no consistent serving penalty from the
inactive diagnostic flag; they do not make active collection free.

The normal CLI workflow is tested separately from padded runtime capture. Its
ordinary tracer uses eager execution; the real padded decode validation above
uses actual runtime graph captures and native operation replay. Multi-token CLI
tracing fails closed on an existing global taint conflict (`NUM_REQS` equals
`NUM_TOKS` during decode). The three attempted four-output-token traces and their
failures are retained. The core taint system is not changed in this targeted
follow-up, and the production MoE capture guard remains **32–512 rows** despite
the successful isolated small-row operation tests. Full CLI decode support
remains an explicit limitation.

Normal one-output-token CLI gates trace real weights, resolve native operations,
profile, repeat with unchanged SQLite rows, and export/verify/import the result.
The completed gates are:

| Model | Stored timing rows | Input-aware signatures | Repeat adds / export round-trip |
| --- | ---: | ---: | --- |
| SmolLM2-1.7B | 84 | 1 | 0 / pass |
| OLMo-2-1B | 91 | 1 | 0 / pass |
| Qwen2.5-AWQ | 77 | 1 | 0 / pass |
| Qwen3 FP8 MARLIN MoE | 102 | 12 | 0 / pass |

Every existing timing row remains unchanged on repeat. The CI contract list
passes **157 tests and 149 subtests** in the actual Python 3.10 /
PyTorch 2.10.0+cu128 runtime, including three new observer regression tests.
A separate Python 3.12.4 / PyTorch 2.7.1 CPU run also passes all 157 tests.

The remaining priorities are cross-model/backend MoE evidence, sparse SiLU
lane-occupancy sensitivity if it occurs in real activations, and a separately
scoped fix for the global decode-taint ambiguity. No unsupported alias or broad
project change is bundled into this follow-up.

Raw scripts, captures, failed candidates, timings and workflow logs are retained
in `/mnt/nfs/tchauhan/fingerprint-heldout-study` on mew1 and in the corresponding
local study directory. Historical validation remains unchanged.
