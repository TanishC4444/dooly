"""Explicit input-work tracing; diagnostic GPU work never becomes measured work."""

import itertools
import os
from contextlib import contextmanager

_COUNTER = itertools.count()
_ACTIVE = {}
_RECORDS = {}
_MARKER = "DOOLY_INPUT_ANALYSIS"
_TAG = " DOOLY_REGIME_ID:"


def enabled():
    return os.environ.get("DOOLY_INPUT_REGIMES", "0") == "1"


def annotation_tag(module):
    identifier = _ACTIVE.get(id(module))
    return "" if identifier is None else _TAG + str(identifier)


@contextmanager
def capture(module, args, kwargs):
    from . import (
        is_taint_tracking_enabled,
        disable_taint_tracking,
        enable_taint_tracking,
    )

    if not enabled() or not is_taint_tracking_enabled():
        yield
        return
    is_silu = type(module).__name__ == "SiluAndMul"
    is_moe = hasattr(module, "moe_config") and hasattr(module, "router")
    if not (is_silu or is_moe):
        yield
        return
    import torch
    from torch.profiler import record_function
    from .tensor import strip_taints
    from doolyprof.profiler.input_regimes import observe_silu, moe_record_from_counts

    if is_moe:
        # Device evidence is checked again when binding the final fingerprint.
        method = getattr(module, "quant_method", None)
        if (
            method is None
            or "fp8" not in type(method).__module__.lower()
            or getattr(method, "marlin_input_dtype", None) is not None
        ):
            raise ValueError(
                "Input-work MoE capture currently requires the tested FP8 MARLIN backend"
            )
    import vllm

    if (
        vllm.__version__ != "0.17.1"
        or torch.cuda.get_device_capability() != (8, 0)
        or torch.cuda.get_device_name() != "NVIDIA A100 80GB PCIe"
    ):
        raise ValueError("Input-work capture is validated for vLLM 0.17.1 on A100 only")
    identifier = next(_COUNTER)
    previous = _ACTIVE.get(id(module))
    _ACTIVE[id(module)] = identifier
    observed = {}
    original = None
    if is_moe:
        if getattr(module, "expert_map", None) is not None:
            raise ValueError("Input-work adapter has no validated EP routing contract")
        original = module.router._compute_routing

        def route(*a, **k):
            result = original(*a, **k)
            observed["ids"] = result[1]
            return result

        module.router._compute_routing = route
    try:
        yield
        # Outside the target MODULE's scope, and separately marked for removal
        # from enclosing module scopes. No CPU/GPU timestamp-overlap attribution.
        with record_function(_MARKER):
            disable_taint_tracking()
            try:
                with torch._C.DisableTorchFunction():
                    if is_silu:
                        plain, _, _ = strip_taints(args, kwargs)
                        if not plain or not isinstance(plain[0], torch.Tensor):
                            raise ValueError("No supported SiLU tensor input")
                        if plain[0].shape[-1] not in (3072, 9728, 16384) or not (
                            1 <= plain[0].shape[0] <= 512
                        ):
                            raise ValueError(
                                "SiLU capture is validated at activation widths 1536/4864/8192 and up to 512 rows"
                            )
                        record = observe_silu(plain[0])
                    else:
                        if "ids" not in observed:
                            raise ValueError(
                                "MoE router was not observed; refuse generic reuse"
                            )
                        plain, _, _ = strip_taints((observed["ids"],), {})
                        ids = plain[0]
                        hidden = args[0] if args else kwargs.get("hidden_states")
                        if (
                            hidden is None
                            or hidden.dtype != torch.bfloat16
                            or hidden.shape[-1] != 2048
                        ):
                            raise ValueError(
                                "MARLIN input-work capture requires the tested BF16 hidden width 2048"
                            )
                        experts = int(module.moe_config.num_local_experts)
                        if (
                            experts != 128
                            or ids.shape[1] != 8
                            or not (32 <= ids.shape[0] <= 512)
                        ):
                            raise ValueError(
                                "MARLIN capture is validated for 128 experts, top-k 8 and 32..512 rows"
                            )
                        counts = (
                            torch.bincount(ids.flatten().long(), minlength=experts)
                            .cpu()
                            .tolist()
                        )
                        if len(counts) != experts:
                            raise ValueError(
                                "Observed router IDs exceed the actual expert inventory"
                            )
                        record = moe_record_from_counts(
                            counts, int(ids.shape[0]), int(ids.shape[1])
                        )
                _RECORDS[identifier] = record
            finally:
                enable_taint_tracking()
    finally:
        if original is not None:
            module.router._compute_routing = original
        if previous is None:
            _ACTIVE.pop(id(module), None)
        else:
            _ACTIVE[id(module)] = previous


def finalize_trace(trace):
    """Attach recipes and remove diagnostic work using CPU launch identities."""
    events = trace.get("traceEvents", [])
    scopes = [
        e
        for e in events
        if e.get("cat") == "user_annotation" and e.get("name") == _MARKER and "dur" in e
    ]

    def diagnostic(e):
        return any(
            (e.get("pid"), e.get("tid")) == (s.get("pid"), s.get("tid"))
            and s["ts"] <= e.get("ts", -1)
            and e.get("ts", -1) + e.get("dur", 0) <= s["ts"] + s["dur"]
            for s in scopes
        )

    cpu = [
        e
        for e in events
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset") and diagnostic(e)
    ]
    external = {e.get("args", {}).get("External id") for e in cpu} - {None}
    correlation = {e.get("args", {}).get("correlation") for e in cpu} - {None}
    cpu_ids = {id(e) for e in cpu}
    kept = []
    attached = 0
    removed = 0
    for event in events:
        args = event.get("args", {})
        if id(event) in cpu_ids or (
            event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            and (
                args.get("External id") in external
                or args.get("correlation") in correlation
            )
        ):
            removed += 1
            continue
        name = event.get("name", "")
        if _TAG in name:
            prefix, tag = name.rsplit(_TAG, 1)
            if not tag.isdigit() or int(tag) not in _RECORDS:
                raise ValueError("Missing input-work evidence for annotated module")
            event["name"] = prefix
            event.setdefault("args", {})["dooly_input_regime"] = _RECORDS[int(tag)]
            attached += 1
        kept.append(event)
    trace["traceEvents"] = kept
    trace["dooly_input_regimes"] = dict(
        version=1, attached=attached, diagnostic_events_removed=removed
    )
    _RECORDS.clear()
    return trace
