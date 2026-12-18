# Researcher readiness audit

**Historical audit:** the later [full-model RF integration](full-model-rf-integration.md) adds the CLI timing path and resolves the CPU double-counting integration gap below. Async serving accuracy remains unvalidated.

Verdict: the frozen full-model RF is reproducible on its recorded deployment. The new calibration/padding/fingerprint contracts have been checked on the native vLLM 0.17.1 stack. This is **not yet an end-to-end validation against the paper's asynchronous serving benchmark**.

## Verified evidence

- Frozen best artifact SHA256: `d6336929b17e2d5c3595ca370db7afff9e92fed468116152620006171b2d485a` (`variants.full`, algorithm v2, `/mnt/nfs/tchauhan/dooly-rf-rigor-20261217/models.pkl`). It is not the current v3 training recipe or the later uncertainty wrapper.
- Current inference code reproduced all 756 saved default and 756 saved extrapolation predictions exactly: 1,512 checks, maximum difference 0 ms. This checks compatibility, not new independent accuracy.
- Current padded operation lookup reproduced all 170 distinct saved baseline states exactly. All 756 clean measurement records passed execution-evidence validation. Legacy operation timing provenance was preserved; it did not become fingerprinted by setting a flag.
- Historical rigorous test: 45 training workloads; 36 separate test workloads; six exact-state-overlap observations excluded, leaving 750 observations/168 states. Same-denominator observation-weighted MAPE was approximately **3.00% baseline → 0.879% raw RF**. Equal-phase MAPE was **8.66% → 1.85%**. Raw RF had 45 regressing states. Its default bounded version had different accuracy/regressions; these must not be mixed.
- New CPU reanalysis of complete fixed-batch workloads from those saved records: **8.648% → 1.356% workload MAPE**, all **21/21** eligible workloads improved. Each workload used median total time across three repetitions. Two entire workloads with training-state overlap were excluded; no individual steps were deleted from a summed workload. These are sums of synchronized engine-step times, not native generation wall time, TTFT or TPOT. This subset was selected after the original experiment and is supplementary, not a new untouched test.
- Actual current DoolySim scheduler/output APIs completed three requests/twelve tokens in each synchronous and asynchronous CPU canary on vLLM 0.17.1 without initializing CUDA. **Timings were deliberately synthetic**: these canaries validate API operation, not padding, RF or serving accuracy.
- **325 native unit tests and 154 subtests passed** (128.91 seconds); the final standalone-compatible shape fixture revision also passed all 30 taint/shape tests. Logs are supplied alongside this report. Strict `DOOLY_EXECUTION_FINGERPRINT=1` remained enabled. Signature fixtures now explicitly carry synthetic execution contracts; two shape-allocation tests explicitly allocate on CPU. Production validation was not weakened.

## Comparison with the research paper

Source: [Dooly paper, §7.1, Appendix F and G](https://arxiv.org/html/2605.07985v1).

| Aspect | Paper serving evaluation | Our residual benchmark |
|---|---|---|
| Relevant shared deployment | A100, Qwen3-32B TP2, vLLM 0.17.1, FlashInfer | Same general configuration; exact device identities recorded separately |
| Scheduling | Asynchronous; 8,192-token prefill chunks | Synchronous, fixed step arrivals and generation lengths |
| Workload | ShareGPT4, 0.5 requests/s for larger models | Synthetic token sequences and controlled sizes |
| Accuracy target | Request TTFT/TPOT distributions | Clean synchronized engine-step time |
| Published aggregate | TTFT <5%, TPOT <8% MAPE | 0.879% observation-weighted step MAPE on one saved test |

The paper also studies fixed-batch latency separately in Appendix G. Our complete-batch reanalysis is closer to that question, but uses different models/workloads and summed step labels. Neither comparison establishes reproduction of the paper's numbers or a direct improvement over its request-level accuracy. Exact paper trace/timing artifacts were not available in the inspected repository; older local ShareGPT runs used different length distributions and lacked this correction/protocol.

## Integration and compatibility limits that remain

1. **Normal `doolysim` CLI does not automatically apply the full-model RF or its padded wrapper.** The new `FullModelResidualPredictor` is an explicit API. Passing its artifact to an unrelated CLI run does not activate it.
2. **Label boundary matters.** Clean calibration includes scheduling, dispatch and output handling, with per-step CUDA synchronization. DoolySim separately models host work. Installing this RF in its GPU-only slot can double-count CPU time; applying it unchanged to asynchronous serving would change the meaning of the prediction. A verified step-total/overlap integration and compatible calibration protocol are needed first.
3. **Version gap:** main requirements advertise vLLM 0.33.0/Torch 2.14/Python 3.11, but the clean real-model calibration adapter explicitly supports vLLM 0.17.1/FlashInfer only and rejects other versions. The available `dooly-vllm-0330` environment did not actually contain Torch/vLLM, so it could not validate that stack. Installing isolated pytest tools did not change shared runtime packages. No 0.33 compatibility claim is made.
4. **Deployment identity cannot be relabeled.** The current source has a new source-tree identity even where predictions are numerically unchanged. Reproduce the old score with its frozen source/artifact, or replay existing clean labels under the new baseline identity before fitting a new artifact. Replay does not require another GPU run when the recorded execution deployment remains compatible.
5. **Regression control is empirical.** Later uncertainty checks reduced regressions in another test but did not eliminate them. The envelope candidates lost accuracy and remain rejected. They were not substituted for the best frozen model. No evidence establishes improvement for every future state, cross-model transfer, tail accuracy or universal sub-1% error.

## What is safe to tell the researchers

“We added optional clean full-model calibration alongside DoolyProf's operator profiles, retaining execution fingerprints and physical-row padding. On one Qwen3-32B/A100 TP2 deployment, a frozen residual RF reduced held-out step MAPE from roughly 3.00% to 0.879% (observation-weighted), or 8.66% to 1.85% with equal weight per phase. A supplementary complete-batch reanalysis improved all 21 eligible workloads, from 8.65% to 1.36% workload MAPE. This has not yet been evaluated as an asynchronous TTFT/TPOT correction, and individual states can regress.”

This is a result to discuss with them, not a claim that the complete paper evaluation has been beaten or reproduced.

## Reproduction and evidence

Native root: `/mnt/nfs/tchauhan/dooly-rf-research-verification` (shared across mew0/mew1). `source-clean` is the audited code snapshot. The first archive contained macOS AppleDouble entries and was replaced by a clean archive; its failed collection is not counted as a code test.

```bash
ssh mew1 'cd /mnt/nfs/tchauhan/dooly-rf-research-verification/source-clean && CUDA_VISIBLE_DEVICES="" DOOLY_EXECUTION_FINGERPRINT=1 /mnt/nfs/tchauhan/dooly-clock-rf-20261217/env/bin/python -m pytest doolyprof/tests -q'
ssh mew1 '/mnt/nfs/tchauhan/dooly-clock-rf-20261217/env/bin/python /mnt/nfs/tchauhan/dooly-rf-research-verification/verify_artifacts.py'
ssh mew1 'tail -30 /mnt/nfs/tchauhan/dooly-rf-research-verification/native-tests-final.log'
```

See `ARTIFACT-VERIFICATION.json`, `SIMULATOR-CANARY-0.json`, `SIMULATOR-CANARY-1.json`, and test logs. No new whole-model GPU runs or researcher messages were sent during this audit. Existing measurements and rejected candidates remain unchanged.
