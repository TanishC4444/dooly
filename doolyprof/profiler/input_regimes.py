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


def _uniform_pair_class(lanes):
    pairs = sorted(sum(v != 0 for v in lanes[i : i + 2]) for i in range(0, 8, 2))
    if pairs == [0, 0, 2, 2]:
        return (32, 32, 32, 32, 0, 0, 0, 0), pairs
    if pairs == [1, 1, 1, 1]:
        return (32, 0, 32, 0, 32, 0, 32, 0), pairs
    return None


def _silu_record(rows, width, histogram, *, uniform_pairs=False):
    _integer(rows, "rows", 1)
    _integer(width, "width", 256)
    if width % 256:
        raise ValueError("SiLU adapter requires activation width divisible by 256")
    if type(uniform_pairs) is not bool:
        raise ValueError("Invalid uniform SiLU alias flag")
    counts = Counter()
    for lanes, count in histogram:
        if not isinstance(lanes, list) or len(lanes) != 8:
            raise ValueError("Need eight vector-component lane counts")
        _integer(count, "warp count", 1)
        for value in lanes:
            _integer(value, "zero lane count")
            if value > 32:
                raise ValueError("Zero lane count exceeds warp width")
        if uniform_pairs and any(value not in (0, 32) for value in lanes):
            raise ValueError("Uniform SiLU alias requires full-lane components")
        counts[tuple(32 if value else 0 for value in lanes)] += count
    if sum(counts.values()) != rows * width // 256:
        raise ValueError("Histogram does not cover every native vec128 warp")
    pair_class = None
    if uniform_pairs:
        if (
            width not in (1536, 4864, 8192)
            or rows > 512
            or (width == 8192 and rows > 32)
            or len(counts) != 1
        ):
            raise ValueError("Unsupported uniform-pair SiLU contract")
        pair_class = _uniform_pair_class(next(iter(counts)))
        if pair_class is None:
            raise ValueError("Unsupported uniform-pair SiLU mask")
        counts = Counter({pair_class[0]: rows * width // 256})
    divisor = math.gcd(*counts.values())
    normalized = [
        [list(lanes), count // divisor] for lanes, count in sorted(counts.items())
    ]
    record = dict(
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

    if uniform_pairs:
        record["key"] = dict(
            kind="silu_vec128_uniform_pairs_v1",
            zero_components_per_pair=pair_class[1],
            domain="finite_abs_le_80_fp32_normals_or_zero",
        )
        record["recipe"]["uniform_pairs"] = True
    return record


def silu_record_from_histogram(rows, width, histogram, *, uniform_pairs=False):
    """CPU contract constructor; GPU captures use observe_silu."""
    return _silu_record(rows, width, histogram, uniform_pairs=uniform_pairs)


def observe_silu(tensor, *, uniform_pair_alias=True):
    """vLLM vec128: 32 lanes each consume eight adjacent FP16/BF16 values.

    Each component records whether a zero path is present in that division round.
    Only validated, full-lane uniform pair patterns share the new alias key.
    Wide 8192 activations above 32 rows retain their legacy key.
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
    uniform = False
    if (
        uniform_pair_alias
        and combined // 2 in (1536, 4864, 8192)
        and rows <= 512
        and (combined // 2 != 8192 or rows <= 32)
        and len(histogram) == 1
        and _uniform_pair_class(histogram[0][0]) is not None
    ):
        full = zero.reshape(rows, -1, 32, 8).all(-2)
        uniform = bool((full == zeros).all())
    return _silu_record(rows, combined // 2, histogram, uniform_pairs=uniform)


def moe_record_from_counts(
    counts, tokens, top_k, *, tile_bucket_size=1, active_bucket_size=0
):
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
    if type(tile_bucket_size) is not int or tile_bucket_size not in (1, 4):
        raise ValueError("Unsupported MoE tile bucket")
    if tile_bucket_size != 1 and not (
        256 <= tokens <= 512 and len(counts) == 128 and top_k == 8 and all(counts)
    ):
        raise ValueError("MoE tile alias requires the validated all-active contract")
    active = sum(c > 0 for c in counts)
    if type(active_bucket_size) is not int or active_bucket_size not in (0, 1, 4):
        raise ValueError("Unsupported active-expert bucket")
    if active_bucket_size and not (
        tile_bucket_size == 1
        and 256 <= tokens <= 512
        and len(counts) == 128
        and top_k == 8
        and active < 128
        and (active_bucket_size == 1 or active >= 64)
    ):
        raise ValueError("Unsupported partial-active MoE contract")
    block = marlin_block_m(tokens, top_k, len(counts))
    tiles = [(c + block - 1) // block for c in counts]
    # Preserve exact totals for legacy and unsupported contracts. Four-tile
    # aliases require the separately validated large, all-experts-active case.
    # Exact counts remain a replay recipe; expert identities are not hashed.
    record = dict(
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

    if tile_bucket_size != 1:
        record["key"].pop("total_tiles")
        record["key"].update(
            kind="marlin_moe_all_active_tiles_v2",
            tile_bucket_start=(sum(tiles) // tile_bucket_size) * tile_bucket_size,
            tile_bucket_size=tile_bucket_size,
        )
        record["recipe"]["tile_bucket_size"] = tile_bucket_size
    if active_bucket_size:
        record["key"].update(
            kind="marlin_moe_partial_active_v2",
            active_expert_bucket_start=(active // active_bucket_size)
            * active_bucket_size,
            active_expert_bucket_size=active_bucket_size,
        )
        record["recipe"]["active_bucket_size"] = active_bucket_size
    return record


def observe_moe_counts(counts, tokens, top_k):
    """Choose bounded MARLIN sharing; smaller active footprints remain exact."""
    _integer(tokens, "tokens", 1)
    _integer(top_k, "top_k", 1)
    if 256 <= tokens <= 512 and len(counts) == 128 and top_k == 8:
        active = sum(c > 0 for c in counts)
        if active == 128:
            return moe_record_from_counts(counts, tokens, top_k, tile_bucket_size=4)
        return moe_record_from_counts(
            counts, tokens, top_k, active_bucket_size=4 if active >= 96 else 1
        )
    return moe_record_from_counts(counts, tokens, top_k)


def validate(record):
    if not isinstance(record, dict) or record.get("version") != 1:
        raise ValueError("Invalid input-work record version")
    if record.get("kind") == "silu_packed_warps":
        expected = _silu_record(
            record["rows"],
            record["width"],
            record["recipe"]["histogram"],
            uniform_pairs=record["recipe"].get("uniform_pairs", False),
        )
    elif record.get("kind") == "marlin_moe":
        expected = moe_record_from_counts(
            record["recipe"]["counts"],
            record["rows"],
            record["recipe"]["top_k"],
            tile_bucket_size=record["recipe"].get("tile_bucket_size", 1),
            active_bucket_size=record["recipe"].get("active_bucket_size", 0),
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
    observed = observe_silu(
        tensor, uniform_pair_alias=record["recipe"].get("uniform_pairs", False)
    )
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
