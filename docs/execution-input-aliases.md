# Validated input-work sharing and MoE active footprints

> Natural-routing follow-up: new captures now keep exact active counts below
> **96**, retaining four-expert sharing at 96–127. See the
> [natural and held-out workflow validation](execution-input-natural-validation.md).
> This document preserves the earlier d072b3a study and its historical tables;
> its 64-expert sharing boundary is superseded for new captures.

This follow-up starts from commit
`32a6bcf44f39b45fc51125c6031dfbd0b8633968`. It changes the two operation-specific
input-work helpers/capture call, focused tests and documentation. Generic
execution extraction, signatures, database logic, timers, scheduling, padding
policy, simulator and residual correction are unchanged.

The accepted aliases preserve the tested **5% timing-error tolerance**, not
identical latency. All 10% results are reported too. The current natural traces
show **no profile-count reduction**: 198 SiLU observations still need 28 profiles;
27 production-supported natural MoE observations still need 27. The savings
below occur in the native controlled workloads, not a new whole-model speedup.

## Accepted SiLU rule

For native `SiluAndMul` / `_C::silu_and_mul`, share only two classes of
**spatially uniform, full-lane** zero masks:

- Two complete adjacent zero-component pairs and two nonzero pairs.
- One zero component in each of the four adjacent pairs.

Every warp must have exactly the same eight-component mask. Every component
must be zero in all 32 lanes or nonzero in all 32. Mixed lane occupancy,
different masks across warps, other pair layouts, dense inputs and all-zero
inputs keep their existing identities.

For eight adjacent activation values, these repeat throughout the input:

| Class | Examples that now share | Canonical profiling pattern |
| --- | --- | --- |
| Two zero pairs | `0000vvvv`, `vvvv0000` | `0000vvvv` |
| One zero per pair | `0v0v0v0v`, `v0v0v0v0` | `0v0v0v0v` |

Here `0` is zero and `v` an ordinary nonzero activation. The two rows remain
different keys. Neither exact nonzero values nor their positions are hashed.

The alias is enabled at activation widths **1536/4864, rows 1–512**, and
**8192, rows 1–32**. Width 8192 above 32 rows remains supported with its legacy
path key; it does not use the alias. The existing contiguous FP16/BF16, finite
absolute-value ≤80, FP32-normal-or-zero domain and native vec128 launch checks
remain. Only the activation half is summarized.

The new key kind is `silu_vec128_uniform_pairs_v1`. A matching canonical
histogram is retained as the replay recipe. Legacy recipes explicitly verify
against the legacy observer mode, so an old uniform-mask record is not silently
converted into a new identity.

## Accepted MARLIN MoE rule

For the existing BF16 hidden-width-2048, 128-expert/top-k-8 MARLIN contract,
new captures at **256–512 physical rows** use:

| Actual routing | Timing key |
| --- | --- |
| All 128 experts active | Four-tile interval, e.g. total tiles 140–143 |
| 64–127 experts active | **Exact total tiles**, plus a four-expert interval, e.g. active experts 124–127 |
| Fewer than 64 experts active | Exact total tiles and exact active-expert count |

Rows 32–255 retain the legacy tile key. Capture below 32 rows remains
unsupported. The original runtime/hardware/backend/TP/EP guards remain.

The all-active and partial-active namespaces are
`marlin_moe_all_active_tiles_v2` and `marlin_moe_partial_active_v2`.
Exact per-expert counts remain a reconstruction recipe, not a tensor-content
hash. Replay still preserves native router work and weights. The separate
activated-experts profile-grid axis is not restored; the needed footprint
summary lives in the input-work key.

**Why another field is necessary:** the earlier collision search forced coverage
of all experts. It did not establish tile-only equivalence across active
footprints. New controls at 387 rows have the same 128 tiles but 128 versus 48
active experts, with measured costs about **530.56 versus 437.16 µs**. An active
footprint distinction is necessary, even when total tiled work matches.

A binary all-active/partial split alone was insufficient. In the full cache
sequence, a 127-active-expert route at 272 rows/131 tiles reused an 89-expert
timing: **516.49 µs actual versus 450.43 µs cached, 12.79% error**. The selected
four-expert footprint bins separate those cases.

Tile intervals are deliberately **not** used for partial routes. Combining
four-tile and four-active-expert intervals reached **6.74%** pairwise spread.
Even two-tile intervals reached **5.60%**. Both are rejected.

## What the cache audit shows

The audit invokes the real `ModuleComparator.prune_overlaps` and SQLite coverage
logic with native GPU fingerprints and measured timings. It is not thousands of
normal CLI model launches. ModuleInfo contract scaffolds normalize the known
operation/config/shape/dtype within each family; they are not a full parser
replay of every measured state. Each dataset uses separate databases so measurements
from different GPUs/sessions are not mixed.

For identical SiLU reconstruction work, both policy caches use the same
measured profile timing. Distinct reconstruction uses the interleaved candidate
measurement. MoE forced-count matrices measure alias/collision error; their
new-profile timings are the native measured count workloads.

| Dataset | Existing PR: profiles / errors >5% | Selected policy: profiles / errors >5% |
| --- | ---: | ---: |
| SiLU, 702 natural + stress observations | **140 / 7** | **118 / 7** |
| MoE routing controls, 721 observations | **198 / 40** | **221 / 0** |
| MoE partial-active controls, 840 observations | **18 / 210** | **134 / 0** |
| MoE joint tile/active controls, 1,434 observations | **41 / 325** | **129 / 0** |

There are **zero additional >5% misses** in these sequences. Selected policies
have no >10% errors. SiLU's seven existing sparse-mask misses remain unchanged.

MoE cannot honestly claim fewer total profiles than the unsafe old tile-only
key in those mixed matrices. Some old “reuse” was incorrect. The useful savings
are visible against a tested exact-active-footprint correction:

| Dataset | Exact tiles + exact active footprint | Selected bounded sharing |
| --- | ---: | ---: |
| MoE routing controls | 318 profiles, 0 errors >5% | **221 profiles, 0 errors >5%** |
| MoE partial-active controls | 150 profiles, 0 errors >5% | **134 profiles, 0 errors >5%** |
| MoE joint controls | 248 profiles, 0 errors >5% | **129 profiles, 0 errors >5%** |

Within the **507 fully active routing controls**, exact tile totals produce
164 distinct profile groups; four-tile sharing produces **79**. This is a
controlled-workload result, not a reduction observed in the natural MoE traces.

Mean absolute cache-timing errors in the 702-case SiLU sequence are
**0.75% → 0.85%**, with the same seven >5% cases and same maximum **6.76%**.
The large dense-versus-zero-work distinction is preserved. In the 721-case MoE
sequence, mean error improves **1.24% → 0.65%**, maximum **18.44% → 4.16%**.

The earlier natural MoE example with **141 versus 143 tiles** remains separate:
it has **96 versus 94 active experts**. Similar timings in that individual pair
do not validate a general joint alias; the prospective tests above reject one.

## Prospective GPU validation and rejected candidates

Environment: vLLM 0.17.1, PyTorch 2.10.0+cu128, A100 80GB PCIe, TP1 without EP.
Both execution/input-work flags remain enabled throughout tracing and profiling.

- Unrestricted four-zero-component SiLU: 2,100 pairs and an independent
  2,100-pair repeat. The repeat has one **5.0023%** failure; it is not rounded
  into a pass.
- Packed-pair SiLU screen: 2,376 pairs. Wide 8192-row147/195 cases reach
  4.98–4.99%, so they are excluded from the production alias. The accepted
  shape subset has **1,848 pairs, maximum 3.51%**.
- Independent SiLU value controls: **1,140 numerical pairs pass**, including
  ±80 and tiny representable nonzero values; maximum error **3.32%**.
- Three dense real-input replays: **702 matched native/baseline/alias triples**
  pass numerical references, with original physical sizes and stress labels.
- MoE discovery: **392 states**; unrestricted tile buckets fail and expose
  active-footprint collisions.
- Refined MoE routing controls: **721 states**, including new real captures from
  layers 7/31, additional to layers 5/19/41.
- Fixed-tile active-count controls: **840 states**. Active-count bucket widths
  32/16/8 fail; width 4 passes calibration and held-out tests. Across the complete
  sequence its largest within-key spread is **4.83%**.
- Joint tile/active factorial controls: **1,434 accepted states**. Exact tiles
  plus four-expert bins pass with maximum spread **4.67%**; joint tile coarsening
  fails. One group in the first attempt lacked attributed device events and was
  rejected by the strict guard. Complete accepted groups contribute 1,066
  states; the remaining groups were retaken with fresh probes, adding 368.
  The failed trace/log are retained; missing evidence is never accepted.
- Additional actual padded capture: **44 records**, including **14 padded
  records**, from new prompts/layers 7/31 of the same Qwen3 checkpoint. Actual
  graph sizes are `[1,2,4,8,16,24,32]`, mode `FULL_DECODE_ONLY`, compilation
  `NONE`; scheduler state, eligibility and physical rows are saved per record.
  Separate original-versus-count-reconstructed operation replay passes all 44
  graph pairs: median error **0.18%**, maximum **0.87%**.

MoE numerical graph checks compare each execution with its own eager reference.
A representative timing recipe need not produce the original model output.
The production observers are read-only; routing/activation interventions are
test-only fixtures.

## Integration, overhead and compatibility

The normal SiLU CLI baseline produces 84 rows. Test-only activation traces then
add one row for each of the two work classes. The paired masks within each class
add **zero** rows; restored natural/alias traces reuse, old timing rows remain
unchanged, and export/verify/import passes. A release-source smoke deletes one
alias timing only in an isolated database copy and successfully remeasures it
with native graph capture required, preserving all other rows.

The real-weight MoE all-active intervention gate profiles tile129, reuses
tile131 in the same interval, profiles the next interval at tile132, then reuses
the first interval. Its database ends at 92 rows and passes export/import.

A final-source partial-route capture adds **one SharedFusedMoE timing** to that
database. An identical repeat adds zero. A separately labeled **synthetic
same-key recipe serialization/cache control** changes the active count from127
to124, adds zero rows and preserves every old timing. That control is not
reported as a newly captured generation. Export/verify/import passes for all
93 rows.

The CI contract list passes **166 tests and 149 subtests** in the actual Python
3.10/PyTorch2.10 runtime. A Python3.12.4/PyTorch2.7.1 CPU run passes all166 tests.
Legacy SiLU and MoE export verification/import also passes.

The collection cost is real and confined to diagnostic tracing:

| Collector condition | Previous median | Selected median |
| --- | ---: | ---: |
| Dense SiLU | 205 µs | 206 µs |
| Uniform zero-pair SiLU | 433 µs | 503–506 µs |
| Partial-lane uniform-presence SiLU control | 431 µs | 494 µs |
| MoE IDs → counts → work record | 124 µs | 131 µs |

The extra SiLU full-lane eligibility check costs a reduction and synchronous
read in candidate zero-pattern cases, even when it rejects a sparse pattern.
The 198 natural dense records remain **exactly equal** to their previous
records. No serving-time speedup or new end-to-end overhead percentage is
claimed.

New aliases/active-footprint records use new key kinds. Old records and timing
rows retain their original identity and provenance; there is no automatic
migration or relabeling. **Retrace to obtain the new policy.** The first new
alias profile is a one-time cost before future sharing.

Remaining limits include sparse SiLU timing sensitivity, conservative bucket
boundaries, unsupported small-row MoE capture and the existing global
`NUM_REQS`/`NUM_TOKS` conflict in normal multi-token CLI tracing. No cross-model
MoE, new simulator accuracy, RF recalibration or asynchronous-serving claim is
made.

[Machine-readable results](execution-input-aliases-validation.json) contain
source and artifact hashes. Raw accepted samples, failed candidates, traces,
scripts and logs are retained under
`/mnt/nfs/tchauhan/fingerprint-alias-study` on mew1 and the corresponding local
study directory.
