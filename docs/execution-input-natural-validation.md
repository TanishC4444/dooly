# Natural MoE input-work validation

The accepted follow-up makes one operation-specific production change:
`observe_moe_counts` retains exact active-expert counts below **96** active experts.
Four-expert sharing remains at **96–127**; all-active tile sharing is unchanged.
No generic fingerprint extraction, tracer hooks, profiler timer, database,
scheduler, padding policy, simulator or residual model changes.

The development model is `Qwen/Qwen3-30B-A3B-FP8`, revision
`d206ba732169f29bb77fbf80fc2c4b81d4d30782`. The held-out checkpoint is
`Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8`, revision
`dcaee4d4dfc5ee71ad501f01f530e5652438fde0`. These have the same supported
architecture/backend contract; this is **not cross-architecture validation**.
The production baseline is `d072b3aefa7c3b5548cf941d94c2a33ecdd7f538`.

## Actual execution and workflow

Each model ran 17 natural workload batches, ten requests per
batch drawn from benchmark examples, at 32/40 tokens per request. Sources were GSM8K, MBPP, SQL Create Context,
XSum, Banking77, multilingual XNLI, repository functions and mixtures. The first
math batch was repeated. These are short natural benchmark prompts, not a
production traffic sample. No routing IDs, logits, hidden values or learned
weights were overwritten during model capture.

All 48 MoE layers were captured per batch: **816 observations per model, 1,632
total**. Actual scheduler/dispatcher evidence gives physical rows **320/400**,
mode `NONE`, eligibility false, and capture sizes `[]` in the normal eager CLI
tracer. This is operation-level prefill validation, not a full padded-decode or
whole-model simulator accuracy result. No deployment padding policy was guessed.
Original active counts ranged **61–125**, held-out **48–122**.

`DOOLY_EXECUTION_FINGERPRINT=1` remains on in every arm. Input-work tracing is on;
feature-off controls remove only its metadata from the same executed trace and
profile with `DOOLY_INPUT_REGIMES=0`. Read-only sidecar work is excluded by the
existing diagnostic-marker/correlation cleanup. Individual versus merged trace
signatures matched exactly for all 48 checked calls. Every scored lookup requires
an exact physical-row match; nearest-size fallback is rejected.

Each policy goes through actual trace parsing, normal resolver/profile CLI,
SQLite coverage/reuse, a repeated CLI invocation, and export/verify/import.
Existing Attention state-hash rejection messages remain in both control and
candidate resolver logs. No guard was weakened. This study verifies complete
**MoE** lookup coverage, not complete whole-model operation coverage.
Held-out DBs begin with the corresponding original-model DB, so reuse across
checkpoints is real. Native references use learned weights and original hidden
states/logits, and verify exactly matching native router IDs. All 1,632 graph
numerical checks passed. The reference calls the production
`Profiler._profile_with_batched_cuda_graph` itself: five warmups, ten calls per
graph, two measurements; six independent blocks retain variability evidence.
The primary score uses the first block, matching the normal profiler protocol.
Earlier distinct-buffer/manual-timer references are preserved as excluded
controls and do not enter these scores.

Routing captures on busy GPUs 2/3 contribute no timing labels. All scored native
references/profiles use GPU0, an A100 80GB PCIe, vLLM 0.17.1, TP1/no EP, FP8
MARLIN, BF16 hidden width 2048, 128 experts, top-k8. Its idle resident allocation
is documented; continuous pmon observed no other-user SM work during timings.
Raw monitoring and source/prompt hashes are retained with the study.

## Accuracy and profile cost

`off` is the normal flag-off profiling grid and stock lookup; it changes both
replay and key behavior. `key_off` is a study-only constant-key control that
keeps the exact captured replay recipe, isolating the hash effect. `tile` is
exact total tiles without active footprint; `exact` adds exact active counts;
`current` is the previous PR's four-active-expert rule starting at 64; `narrow`
is the accepted rule starting at 96.

The **mean error is per isolated MoE operation**, not whole-model accuracy.
`confirmed >5%` additionally requires the stored profile measurement range and
all six native reference block medians to remain beyond the tolerance. Point
threshold crossings near 5% are still reported, not hidden.

| Model | Policy | Mean absolute timing error | Point errors >5% | Confirmed >5% | Observed hash/shape groups |
| --- | --- | ---: | ---: | ---: | ---: |
| original | off | 18.89% | 816/816 | 816 | 2 |
| original | key_off | 11.55% | 637/816 | 556 | 2 |
| original | tile | 2.34% | 60/816 | 41 | 85 |
| original | exact | 1.77% | 7/816 | 0 | 555 |
| original | current | 1.83% | 15/816 | 1 | 299 |
| original | narrow | 1.78% | 7/816 | 0 | 495 |
| heldout | off | 17.64% | 814/816 | 813 | 2 |
| heldout | key_off | 13.23% | 667/816 | 609 | 2 |
| heldout | tile | 1.85% | 36/816 | 20 | 94 |
| heldout | exact | 1.72% | 5/816 | 0 | 560 |
| heldout | current | 1.75% | 7/816 | 0 | 322 |
| heldout | narrow | 1.60% | 7/816 | 0 | 517 |

Equal aggregate miss counts do not mean identical misses. On the original model,
`narrow` fixes two and introduces two point >5% cases versus fully exact hashing;
none is confirmed beyond the measured variability bounds. Versus the previous
PR rule, it fixes eight point misses, including the confirmed bad reuse, and
introduces none on the original model. Held-out transitions are retained in the
JSON report. No zero-error or universal 5% guarantee is claimed.

Do not attribute the entire `off` improvement to hashing: use `key_off` to
separate correct input replay from the additional key distinctions. The stock
`off` lookup averages its activated-expert grid at a token count; it contributes
ten measured rows at the two observed geometries, despite having only two
hash/shape groups. Its full sweep measures 650 MoE rows on the original model.
The input-aware policies profile only observed shapes. Whole-job row counts and
walltimes therefore are not a fair hash-only cost comparison.

The accepted original-model policy uses **495 profiles versus 555** for exact
active counts everywhere, while its error is **1.78%** with
**7/816** point errors >5%. The held-out workload uses **517 observed
groups versus 560** for exact counts, and needs **278 additional MoE profiles**
from the original-model cache instead of 345. Previously measured compatible keys
are reused; repeated CLI runs add zero timing rows and preserve old measurements.
All policy exports verify and import successfully.

A separate fresh **unmodified final-candidate CLI** trace/profile/repeat gate on
the held-out checkpoint also passes: 48 new natural MoE capture records,
48 exact low-active records,
1225 stored timing rows, zero repeat additions,
and successful export/verify/import. Its shared-GPU2 timing values are functional
smoke evidence only and are excluded from all accuracy tables above.

Unchanged non-MoE timings were shared explicitly: original tile/exact/off arms
start from 2,320 normal-CLI common rows with all MoE measurements removed. The
candidate's original-model cache is built using normal export/verify/import of
separately measured exact-count keys below 96 and current keys at/above 96. No
timing is retagged under a different hash. These are exactly the candidate's
selected existing namespaces, verified against every parsed operation. Its
held-out new keys are then profiled through the normal CLI from that original
cache. Profiling walltimes include these different cache states and deliberate
pauses, so no walltime speedup is claimed.

## Exact examples and the targeted correction

`SharedFusedMoE` / `vllm::moe_forward`, 320 physical rows, 128 experts, top-k8,
block_m 32, 126 total tiles:

- The prior key grouped **73 and 75 active experts** into the 72–75 interval.
- On original `python-l32`, layer 39, native timing is **404.68 us**; the cached
  group profile predicts **383.28 us**, a stable error over 5%.
- Exact 75-active replay predicts **402.64 us**. The new capture selects that
  exact-count identity, so this operation receives the appropriate profile.

The issue is cache accuracy for the whole workflow. The active count is not a
universal complete latency model, and this example does not claim every pair of
73/75-active routes differs by more than 5%.

A useful alias remains: original `summary-l40`, layer 1, and repeated math,
layer 0, execute with 400 physical rows and 160 tiles but **112 versus 115 active
experts**. Native timings are **513.59 versus 511.18 us**. They keep the same
112–115 key; exact-active hashing would unnecessarily split this measured pair.
Neither raw hidden values nor token/expert assignment tensors are hashed.

On development data, cutoffs 80/84/88/92/96 require 365/398/433/469/495 groups and
leave 12/9/8/8/7 point errors >5%, respectively. Cutoff 96 is the first tested
cutoff matching the exact policy's seven point errors, while removing the one
confirmed bad reuse from the prior policy. This selection was frozen before
held-out accuracy was scored. It is a bounded empirical guard, not a universal
hardware threshold.

## What stays limited

The accepted rule changes granularity, not recorded fields. Below 96, new
captures hash exact active count plus exact total tiles. At 96–127 they keep
four-expert bins plus exact tiles. Fully active 128-expert runs keep the previous
four-tile bins, supported by earlier native controls; **none of these natural
workloads activated all 128 experts**. Rows 32–255 retain their previous rule;
capture below 32, EP, other architectures/backends/hardware remain outside this
validated capture contract. SiLU behavior is unchanged.

The fingerprint remains an approximation: the point errors above are real
reported misses, and this does not prove every input arrangement/cache state
shares a safe latency. Different keys can still time alike. The prior broad
rule had 77 groups whose observations already met 5% under the constant-key
control; that alone does not establish a safe general alias, because the same
coarser key fails other observed routes. No further coarsening is promoted.

Old records stay readable with their historical identity. **Retrace to obtain
the narrower rule**; flags do not repair old binned traces or convert their
stored timings. The new capture uses separately identified exact-count keys,
not relabeled old measurements.

The 68 focused CPU tests pass. A CPU cache-policy replay of historical GPU
routing-control data also introduces no new >5% misses: 721 routing observations
use 229 profiles with zero misses, 840 partial-active observations use 134 with
zero misses. These are explicitly historical regression replays, not new natural
GPU measurements. Source hashes, all arms, counts, variability and workflow
checks are in [the machine-readable report](execution-input-natural-validation.json).
