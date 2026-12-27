"""Opt-in, replayable input-work evidence for value-sensitive native operations.

This is profiling instrumentation, not a serving hook. No tensor values, token
assignments, addresses or timing durations enter a regime key. Unsupported
contracts fail closed rather than acquiring a generic 'unknown' reuse bucket.
"""

import hashlib
import math
from collections import Counter


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def marlin_block_m(tokens, top_k, experts):
    for value, name in ((tokens, "tokens"), (top_k, "top_k"), (experts, "experts")):
        _integer(value, name, 1)
    if top_k > experts:
        raise ValueError("top_k exceeds experts")
    # vLLM 0.17.1 fused_marlin_moe, non-quantized BF16/FP16 activations.
    return next(
        (b for b in (8, 16, 32, 48, 64) if tokens * top_k / experts / b < 0.9), 64
    )


def _silu_record(rows, width, histogram):
    _integer(rows, "rows", 1)
    _integer(width, "width", 256)
    if width % 256:
        raise ValueError("SiLU adapter requires activation width divisible by 256")
    counts = Counter()
    for lanes, count in histogram:
        if not isinstance(lanes, list) or len(lanes) != 8:
            raise ValueError("Need eight vector-component lane counts")
        _integer(count, "warp count", 1)
        for value in lanes:
            _integer(value, "zero lane count")
            if value > 32:
                raise ValueError("Zero lane count exceeds warp width")
        counts[tuple(32 if value else 0 for value in lanes)] += count
    if sum(counts.values()) != rows * width // 256:
        raise ValueError("Histogram does not cover every native vec128 warp")
    divisor = math.gcd(*counts.values())
    normalized = [
        [list(lanes), count // divisor] for lanes, count in sorted(counts.items())
    ]
    return dict(
        version=1,
        kind="silu_packed_warps",
        rows=rows,
        width=width,
        key=dict(
            kind="silu_vec128_warp_paths_v1",
            histogram=normalized,
            domain="finite_abs_le_80_fp32_normals_or_zero",
        ),
        recipe=dict(
            histogram=[[list(lanes), count] for lanes, count in sorted(counts.items())]
        ),
    )


def silu_record_from_histogram(rows, width, histogram):
    """CPU contract constructor; GPU captures use observe_silu."""
    return _silu_record(rows, width, histogram)


def observe_silu(tensor):
    """vLLM vec128: 32 lanes each consume eight adjacent FP16/BF16 values.

    Each component records whether a zero path is present in that division round.
    Scans run only during diagnostic tracing, outside native timing scopes.
    """
    import torch

    if (
        tensor.ndim != 2
        or not tensor.is_contiguous()
        or tensor.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError("SiLU regime requires contiguous 2-D FP16/BF16 inputs")
    rows, combined = tensor.shape
    if combined % 512:
        raise ValueError("SiLU vec128 adapter requires width divisible by 256")
    a = tensor[:, : combined // 2]
    absolute = a.abs()
    zero = a == 0
    valid = torch.isfinite(a) & (absolute <= 80)
    valid &= zero | (absolute >= torch.finfo(torch.float32).tiny)
    # Real held-out activations overwhelmingly take this path. One bounded
    # host read checks the domain and zero presence before constructing any
    # histogram. Preserve exactly the existing key/recipe in both branches.
    in_domain, has_zero = torch.stack((valid.all(), zero.any())).cpu().tolist()
    if not in_domain:
        raise ValueError("SiLU outside validated finite normal/zero value domain")
    if not has_zero:
        return _silu_record(
            rows, combined // 2, [[[0] * 8, rows * (combined // 2) // 256]]
        )
    zeros = zero.reshape(rows, -1, 32, 8).any(-2)
    codes = (zeros * torch.tensor([1 << i for i in range(8)], device=a.device)).sum(-1)
    counts = torch.bincount(codes.flatten(), minlength=256).cpu().tolist()
    histogram = [
        [[32 if mask & (1 << i) else 0 for i in range(8)], count]
        for mask, count in enumerate(counts)
        if count
    ]
    return _silu_record(rows, combined // 2, histogram)


def moe_record_from_counts(counts, tokens, top_k):
    """Exact local counts, not token/expert assignments. TP1 MARLIN only."""
    _integer(tokens, "tokens", 1)
    _integer(top_k, "top_k", 1)
    if not counts or top_k > len(counts):
        raise ValueError("Invalid expert inventory")
    for count in counts:
        _integer(count, "expert count")
        if count > tokens:
            raise ValueError("An expert may receive a token at most once")
    if sum(counts) != tokens * top_k:
        raise ValueError("Expert counts do not cover every top-k assignment")
    block = marlin_block_m(tokens, top_k, len(counts))
    tiles = [(c + block - 1) // block for c in counts]
    # Exact total padded expert work passed the separate collision search.
    # Neither expert identities nor exact counts fragment the timing key.
    return dict(
        version=1,
        kind="marlin_moe",
        rows=tokens,
        key=dict(
            kind="marlin_moe_tiles_v1",
            experts=len(counts),
            top_k=top_k,
            block_m=block,
            total_tiles=sum(tiles),
            router_work="preserved_v1",
        ),
        recipe=dict(counts=list(counts), top_k=top_k),
    )


def validate(record):
    if not isinstance(record, dict) or record.get("version") != 1:
        raise ValueError("Invalid input-work record version")
    if record.get("kind") == "silu_packed_warps":
        expected = _silu_record(
            record["rows"], record["width"], record["recipe"]["histogram"]
        )
    elif record.get("kind") == "marlin_moe":
        expected = moe_record_from_counts(
            record["recipe"]["counts"], record["rows"], record["recipe"]["top_k"]
        )
    elif record.get("kind") == "requires_parent":
        dependencies = [validate(r) for r in record["recipe"]["dependencies"]]
        expected = parent_record(dependencies)
    else:
        raise ValueError("Unsupported input-work regime")
    if record != expected:
        raise ValueError("Input-work key does not match its reconstruction recipe")
    return record


def key(record):
    from .execution import canonical_json

    validate(record)
    return hashlib.sha256(canonical_json(record["key"]).encode()).hexdigest()


def replay_moe_counts(record, rows):
    validate(record)
    if record["kind"] != "marlin_moe":
        raise ValueError("Not a MoE regime")
    _integer(rows, "rows", 1)
    if rows != record["rows"]:
        raise ValueError("MoE input-work replay is limited to captured physical rows")
    return list(record["recipe"]["counts"])


def expert_ids_from_counts(counts, rows, top_k):
    """Havel-Hakimi construction of distinct top-k assignments per token."""
    import heapq

    moe_record_from_counts(counts, rows, top_k)
    heap = [(-c, i) for i, c in enumerate(counts) if c]
    heapq.heapify(heap)
    result = []
    for _ in range(rows):
        if len(heap) < top_k:
            raise ValueError("Infeasible expert counts")
        chosen = [heapq.heappop(heap) for _ in range(top_k)]
        result.append([i for _, i in chosen])
        for negative, i in chosen:
            if negative < -1:
                heapq.heappush(heap, (negative + 1, i))
    if heap:
        raise ValueError("Unconsumed routing counts")
    return result


def apply_silu_recipe(tensor, record):
    import torch

    validate(record)
    if record["kind"] != "silu_packed_warps":
        raise ValueError("Not a SiLU regime")
    if (
        tensor.ndim != 2
        or tensor.shape[1] != record["width"] * 2
        or not tensor.is_contiguous()
    ):
        raise ValueError("SiLU reconstruction shape differs from captured contract")
    rows, width = tensor.shape[0], record["width"]
    if rows != record["rows"]:
        raise ValueError("Input-work replay is limited to captured physical rows")
    a = tensor[:, :width]
    a.uniform_(-1, 1)
    a.masked_fill_(a.abs() < 0.001, 0.125)
    masks = []
    for lanes, count in record["recipe"]["histogram"]:
        mask = torch.arange(32)[:, None] < torch.tensor(lanes)[None, :]
        masks.append(mask.expand(count, 32, 8))
    zero = torch.cat(masks).reshape(rows, width).to(tensor.device)
    a.masked_fill_(zero, 0)
    observed = observe_silu(tensor)
    if observed["key"] != record["key"]:
        raise ValueError("SiLU reconstruction verification failed")
    return observed


def parent_record(records):
    """Retain dependencies for dedup, but never profile an unreplayable child."""
    return dict(
        version=1,
        kind="requires_parent",
        key=dict(kind="requires_parent_v1", dependencies=[r["key"] for r in records]),
        recipe=dict(dependencies=records),
    )


def contract_for_module(info):
    """Find explicit capture evidence, including raw ops inside native modules."""
    anchor = info.anchor
    if anchor is None:
        return getattr(info, "input_regime", None)
    records = []
    node = anchor
    seen = set()
    while node is not None:
        if id(node) in seen:
            raise ValueError("Cyclic input-work ancestry")
        seen.add(id(node))
        value = node.args.get("dooly_input_regime")
        if value is not None:
            records = [validate(value)]
            break
        node = node.parent
    if not records:
        stack = list(anchor.children.values())
        seen = {id(anchor)}
        while stack:
            node = stack.pop()
            if id(node) in seen:
                raise ValueError("Repeated/cyclic input-work hierarchy")
            seen.add(id(node))
            value = node.args.get("dooly_input_regime")
            if value is not None:
                records.append(validate(value))
            else:
                stack.extend(node.children.values())
    if not records:
        return getattr(info, "input_regime", None)
    name = (info.operation_name + " " + info.module_name).lower()
    if len(records) == 1:
        record = records[0]
        if record["kind"] == "silu_packed_warps" and (
            "silu" in name or "act_and_mul" in name
        ):
            return record
        if (
            record["kind"] == "marlin_moe"
            and info.is_module
            and ("moe" in name or "expert" in name)
        ):
            return record
    return parent_record(records)
