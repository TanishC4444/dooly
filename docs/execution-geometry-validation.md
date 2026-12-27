# Execution geometry validation

Schema v2 includes observed kernel grid and block dimensions. The same kernel symbol can launch more work inside a timed operation without changing the outer input descriptor. The controlled zero-fill slice tests exposed this case. Kernel precision, launch counts, copy bytes, stream grouping, per-stream order and probe compatibility remain part of the guard.

New captures use execution-v2. Valid schema-v1 records retain execution-v1 identity. A v1 measurement cannot authorize v2 reuse. Present and missing geometry produce different records. Each device event carries its own launch dimensions, including repeated symbols launched with different geometries. No timing duration, tensor contents or hardware performance counters enter the hash.

## Completed workflow checks

These checks use baseline commit 559c950 plus the geometry change, with DOOLY_EXECUTION_FINGERPRINT=1 throughout. The model is Qwen2.5-0.5B-Instruct revision 7ae557604adf67be50417f59c2c2f167def9a775, BF16, TP1, FlashAttention 2, vLLM 0.17.1, PyTorch 2.10.0+cu128 and A100 80GB PCIe. DoolyProf uses its default dummy-weight operation-profiling workflow.

- The normal `doolyprof.cli run` completed model loading, tracing, parsing, resolution, native raw-op subprocess profiling, model-bound profiling and database writes. It stored 86 timing rows. All 15 stored signature definitions contain execution-v2 evidence with grid and block dimensions.
- Reprofiling the captured trace through the normal CLI wrote zero timing rows. All 86 previous rows remained unchanged.
- CLI export verification passed for 86 rows and three run files. Import into a new database restored 86 rows.
- The native copy integration measured 14 baseline rows, reused an identical run, measured seven new SiLU rows for an inserted copy, and reused the modified repeat and restored baseline.
- The native geometry integration measured 14 baseline rows, reused an identical run, measured seven new SiLU rows when an internal row slice changed launch geometry, and reused the modified repeat and restored baseline. Unaffected RMSNorm retained its identity. Old rows remained unchanged, and new rows have positive finite timings and run provenance.
- The native focused suite passed 57 tests and 108 subtests. The Python 3.12 CPU CI contract suite passed 139 tests. The new tests cover missing/present geometry, grid/block changes, repeated symbols with different launches, deduplication, serialization, v1 namespace preservation and actual comparator/SQLite reuse decisions.
- A separate replay validated the v2 extractor on 63 archived GPU traces and checked zero-fill comparator decisions at three row counts.

The normal CLI check and controlled interventions are distinct tests. The interventions use a test-local callable wrapper and the native raw-op timer/writers in the integration process. They do not exercise a modified full-model forward or the normal raw-op subprocess path with that wrapper. The baseline CLI check exercises normal subprocess orchestration. The geometry intervention computes half the probe rows, and numerical comparison is restricted to those computed rows. It is a mechanism control, not a replacement model.

The first geometry attempt rejected GPU0 because it had become busy. The successful geometry gate used idle GPU1. Prior host NVML mismatch was handled with a private matching 580.178.04 library, without changing the host installation. Raw logs and traces remain under /mnt/nfs/tchauhan/dooly-geometry-workflow. Compact checks and source hashes are in [execution-geometry-validation.json](execution-geometry-validation.json).

## Timing limits retained by the PR

Equal execution fingerprints do not prove equal latency. Synthetic value interventions reproduced slower native fused SiLU with the same symbols and geometry. At 512 rows, zeroing its activation half increased graph timing by about 60–65%, while zeroing the multiplier half changed little. A separate PyTorch SiLU hardware-counter diagnostic observed additional instructions on zeros. The native fused kernel's exact internal instruction mechanism was not measured by that diagnostic.

Balanced versus skewed native MoE routing also produced about 11% timing difference in one selected 512-token workload with equal observed launch descriptions. These cases require representative input/routing validation and profiling provenance. They do not establish a validated data-summary hash policy.

Native Attention fixed-plan replay and KV-content tests passed selected workloads on FlashAttention and FlashInfer, but they do not establish arbitrary request partition, KV layout, quantization or asynchronous serving coverage. Selected cross-version SiLU/RMSNorm controls do not justify cross-engine reuse. Hardware/engine checks still apply.

This change does not recalibrate residual models, alter a simulator deployment policy, or promote isolated microbenchmarks to a new full-model baseline. Subsequent real-checkpoint SiLU, MoE routing, Attention composition and AWQ/GPTQ MARLIN checks are documented in [real-input validation](execution-real-input-validation.md). Native FP8 GEMM and a general value-dependent reuse policy remain outside the validated scope.

## Reproduce the geometry mechanism gate

Use an idle physical GPU and an environment with the recorded runtime and checkpoint available.

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
python -m doolyprof.tests.native_geometry_integration \
  --model /path/to/Qwen2.5-0.5B-Instruct \
  --gpu 0 --out /path/to/new-geometry-gate
```

Omitting `--trace` captures a fresh model trace. `--trace /path/to/existing_dooly_trace.json` reuses an existing matching model trace. The equivalent shared runner command is `python -m doolyprof.tests.native_execution_integration --intervention half_rows ...`. The original copy gate remains the default intervention.
