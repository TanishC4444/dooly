# Real-input execution fingerprint validation

The follow-up uses PR commit `40dae10116f2faabd9e509be65c0af3f8c1bcacf`,
`DOOLY_EXECUTION_FINGERPRINT=1` before capture through replay, vLLM 0.17.1,
PyTorch 2.10.0+cu128 and A100 80GB PCIe. The new evidence supports keeping
schema v2 geometry. It does **not** validate adding a general tensor-content,
SiLU-zero-fraction or MoE-routing bucket to the production hash.

These tests use actual safetensors checkpoints and native loaded operations.
The activation, routing, attention and linear replays are isolated diagnostics
with explicit physical rows. The model used to obtain inputs runs eagerly;
these controls do not establish padded simulator accuracy. In particular, the
eager activation captures do not measure values in padded CUDA-graph rows;
the earlier synthetic zero-tail result remains relevant to that unvalidated
real-activation regime. Scheduler and
actual dispatcher metadata are retained for live activation/routing captures.

## SiLU: representative inputs did not reproduce the synthetic slowdown

Real `HuggingFaceTB/SmolLM2-135M-Instruct` inputs were captured at
`model.layers.{0,15,29}.mlp.act_fn` (`SiluAndMul`). Five workloads cover prose,
code and mathematics, prefill lengths 32, 128, 257 and 512, a four-request batch,
and decode. Thirty captured inputs were compared with shape-matched random
inputs through native `_C::silu_and_mul`, with numerical checks and three timer
windows per state.

All 30 pairs had equal fingerprints. Median absolute graph-timing difference
was 0.33%; maximum was 4.55%. Every captured activation-half exact-zero fraction
was zero. This is a scoped negative result: it does not overturn the earlier
synthetic zero-mask slowdown, and it does not cover sparse, padded-zero or
other trained models. It gives no reason to charge every ordinary SiLU call
for an input summary or a new hash.

## MoE: a real same-fingerprint timing gap remains

Real `Qwen/Qwen3-30B-A3B-FP8` inputs were captured at
`model.layers.{0,24,47}.mlp.experts` (`FusedMoE`): 128 experts, top-k 8.
On A100 this checkpoint uses the **MARLIN weight-only FP8 fallback**. This is
not a native FP8 tensor-core GEMM validation. Observed device work includes
`vllm::moe::topkGating`, `moe_align_block_size_kernel`,
`count_and_sort_expert_tokens_kernel`, two `marlin_moe_wna16::Marlin` launches,
the fused activation, reduction and a device-to-device copy. Their observed
launch descriptions can remain equal while routed work inside them changes.

Fifteen captured prefill inputs were replayed using their original routing and
two controlled router-logit interventions, balanced and concentrated. Requested
expert IDs were checked against the actual router output. The interventions
also change router weights; they are routing-regime controls, not proof that
one particular histogram statistic alone causes every difference. Loaded
weights and hidden inputs stay fixed within each three-state comparison.

All 15 groups retain equal fingerprints across their three states. Forty-four
of 45 graph numerical checks pass. The failing natural layer-47, 512-token
replay is retained and excluded from graph timing; busy/event timing is stored
separately and is never substituted into a graph comparison.

Examples of graph medians:

| Actual layer and rows | Natural route | Balanced route | Concentrated route |
| --- | ---: | ---: | ---: |
| Layer 0, 32 | 240.1 µs | 420.1 µs | 428.2 µs |
| Layer 0, 128 | 290.4 µs | 440.7 µs | 502.3 µs |
| Layer 0, 512 | 428.6 µs | 575.9 µs | 806.2 µs |

There is also a naturally occurring example: layer 0 with 512 rows takes
428.6 µs for the single-request captured input and 609.5 µs for the four-request
captured input, with the same fingerprint. Their routes use 57 versus 113
experts, with maximum expert loads 298 versus 96. This comparison changes the
real hidden inputs as well as routing and does not isolate a single cause.

A count of active experts alone is insufficient: the balanced and concentrated
512-token controls both visit all 128 experts, yet take 575.9 versus 806.2 µs.
The earlier synthetic 8-expert/top-k-1 bucket is therefore not promoted to this
128-expert/top-k-8 configuration. A new field needs a validated routing summary,
representative profiling-input reconstruction, and integration through trace,
resolution, replay, database reuse and prediction features. Adding a route hash
while profiling unrelated random routes would label the wrong timing.

## Attention: geometry catches useful real dispatch distinctions

Native bound `Attention` was tested on the real SmolLM2 checkpoint with exact
query/context vectors, valid native KV slots and an independent mathematical
attention reference. Eighteen cases were run in each of three FlashAttention-2
processes and two FlashInfer processes: **90 passing cases**. They cover uniform
versus skewed decode, prefill and mixed request layouts, and the boundaries
31/32/33, 127/128/129, 255/256/257 and 511/512/513. Every accepted case passes
both the independent reference and graph-versus-eager comparison.

For FlashAttention, `[64,64,64,64]` versus `[1,1,1,253]` query lengths have equal
visible tensor shapes, request counts and total query/context lengths. Graph
medians are about 12.9 versus 15.8–16.1 µs. The corresponding mixed-query pair is
about 22.0 versus 29.0 µs. Each pair would have equal observed records after
removing launch geometry, but v2 separates them. This directly supports the
geometry field, without hashing every request vector.

FlashInfer prefill and mixed pairs dispatch different observed work and are
also separated (about 10.3 versus 36.5 µs and 23.4 versus 40.7 µs). Its tested
uniform/skewed decode pair retains one fingerprint and nearly equal timing
(about 14.7 µs). This does not prove arbitrary request-composition equivalence.

The first FlashInfer diagnostic failed because the harness mutated inference
metadata outside inference mode. Running the diagnostic in inference mode
fixed that harness error; the failed attempt is not counted among the 90 passes.

## Quantized linear: no new input-value field justified in this scope

Real Qwen2.5-0.5B-Instruct AWQ and GPTQ-Int4 checkpoints exercise their actual
`AWQMarlinLinearMethod` and `GPTQMarlinLinearMethod`, respectively. Inputs are
captured from `self_attn.qkv_proj`, `self_attn.o_proj`, `mlp.gate_up_proj` and
`mlp.down_proj` at 1, 32, 257 and 512 rows. These are native loaded quantized
layers, not substitutions with `torch.mm`.

Each checkpoint passes 16 real/random input pairs, 32 timed states, numerical
graph checks and execution capture. All within-pair fingerprints match. Median
absolute graph differences are 0.24% for AWQ and 0.21% for GPTQ; maxima are
1.56% and 1.38%. These checks do not justify hashing input values, merging
quantization methods, changing weight/configuration identity or claiming
coverage of every AWQ/GPTQ/FP8 implementation.

## Evidence and exclusions

Raw scripts, checkpoints manifests, traces, live scheduler/dispatcher records,
per-state timing samples and rejected attempts are retained under
`/mnt/nfs/tchauhan/fingerprint-real-validation`. Compact results and SHA-256
checksums are in [execution-real-input-validation.json](execution-real-input-validation.json).

The dense and MoE capture harness also wrote generation walltimes after
removing module hooks. Its scheduler/dispatcher bookkeeping wrappers remained
installed. Those walltimes are excluded from clean full-model accuracy claims;
removing module hooks alone is not a clean end-to-end validation.

The production decision is unchanged: retain precision, observed kernels/copies,
launch multiplicity/order, stream grouping, copy sizes, compatible probes and
v2 geometry. Equal fingerprints remain a guard on observed launch work, not a
certificate of equal latency. No new value-dependent reuse adapter is enabled.

## Fresh padded end-to-end workflow

A separate Qwen3-32B BF16, TP2, FlashInfer run exercised the normal CLI and the
PR's clean calibration/strict prediction path on the same source commit.
It uses a new database and new operation tables; historical profiles and RF
artifacts are not reused or relabeled.

The final measured operation grid covers up to eight requests and 512 tokens.
It contains **1,343 compute timing rows, 2,871 collective timing rows and 18
signature definitions**, all 18 with execution-v2 evidence. The initial
four-request grid produced only four samples for the output projection,
argmax and two dtype conversions. The estimator requires at least five and
skipped those four models. Strict prediction correctly rejected the incomplete
cache. Extending the measured grid to eight requests and rebuilding the task's
fresh cache supplied all required models; the guard was not weakened and no
missing timings were synthesized.

The real model deployment has maximum sequence length 512, maximum four
requests, maximum 512 scheduled tokens and 2,048 KV blocks of 16 tokens.
Its **actual** capture sizes are `[1,2,4,8]`. The four dense policy keys were
selected from the fresh signature inventory and checked against the runtime
QKV/output/gate-up/down projection weight shapes on both ranks. Normal and
breakdown predictions receive the same `PaddingPolicy.execution_rows` mapping.
All prediction lookups are required to succeed; silent operation fallbacks
cannot authorize the result.

Five workloads cover single-request prefill lengths 32, 128 and 257, four
128-token requests, and a delayed-arrival mixed workload. Separate execution
probes and three clean synchronized-engine-step repetitions produce **72 clean
steps with 144 rank-level execution evidence records**. Every measurement
passes the PR's scheduler, execution-evidence and physical-row checks. Actual
eligibility/row pairs include 3 scheduled tokens executing 4 rows; 1 and 4
tokens execute 1 and 4 rows. Larger states (32, 67, 128, 257, 384 and 512) are
dispatcher-ineligible and retain their scheduled rows. This small deployment
therefore does not rerun the historical 257-to-272 padding case.

| Workload | Median measured total | Predicted total | Absolute error |
| --- | ---: | ---: | ---: |
| 32-token prefill, one request | 122.68 ms | 126.72 ms | 3.29% |
| 128-token prefill, one request | 122.71 ms | 133.64 ms | 8.90% |
| 257-token prefill, one request | 143.14 ms | 156.29 ms | 9.18% |
| 128-token prefill, four requests | 163.78 ms | 179.91 ms | 9.85% |
| Delayed-arrival mixed workload | 277.52 ms | 297.27 ms | 7.12% |

Each workload has equal weight; measured totals are medians of three complete
repetitions. **Uncorrected padded MAPE is 7.67%.** New residuals were computed
against this fresh baseline, but no RF correction was trained or applied.
These five workloads validate the current plumbing and bounded accuracy;
they are not a fingerprint-off A/B comparison, a replacement for the older
34-workload RF benchmark, or evidence that fingerprinting caused a particular
accuracy improvement. Labels use the declared synchronous step protocol,
not asynchronous serving or cold-start latency.

The collector has a task-local, one-time runtime projection audit around its
profiling RPC. A first attempt failed in that audit adapter before collecting
labels and is excluded. The successful retry uses the corrected adapter and
unchanged PR measurement/dispatch/prediction logic. Checkpoint checksum reuse
is checked against a fresh 17-shard SHA-256 manifest that agrees with the
completed original collector verification, and against file sizes and
modification times. No weight-identity requirement is bypassed. NFS/library
prefetch reads finish before the successful measurement pass.

The initial timing export, verification and re-import preserved 1,267 compute
and 2,871 collective rows and three run files. That export preceded the grid
extension and clean-label insertion; it does not certify export of the later
calibration rows.

A final normal CLI reprofile of the expanded grid exits successfully, adds no
compute or collective timings and preserves every prior timing row unchanged
(1,343 compute and 2,871 collective rows before and after). GPUs 2 and 3 are
released after validation. The focused CPU fingerprint/geometry/noninterference/
padding regression suite passes 38 tests.

Subsequent opt-in fixes and deeper validation of these gaps are documented in [input-sensitive profiling](execution-input-regimes.md). The limits above describe the earlier v2-only result.
