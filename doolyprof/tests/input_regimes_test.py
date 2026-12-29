"""CPU contracts for work keys and faithful, non-value-hashing recipes."""

import copy, collections, unittest
from doolyprof.profiler.input_regimes import (
    silu_record_from_histogram as silu,
    moe_record_from_counts as moe,
    key,
    validate,
    replay_moe_counts,
    expert_ids_from_counts,
)


class RegimeTests(unittest.TestCase):
    def test_zero_fraction_does_not_identify_packed_work(self):
        self.assertNotEqual(
            key(silu(4, 256, [[[32] * 8, 2], [[0] * 8, 2]])),
            key(silu(4, 256, [[[32, 0] * 4, 4]])),
        )

    def test_uniform_replication_has_one_silu_key(self):
        self.assertEqual(
            key(silu(4, 256, [[[0] * 8, 4]])), key(silu(8, 256, [[[0] * 8, 8]]))
        )

    def test_exact_counts_and_expert_names_do_not_fragment_moe(self):
        a = moe([9, 7, 9, 7], 16, 2)
        self.assertEqual(key(a), key(moe([10, 6, 10, 6], 16, 2)))
        self.assertEqual(key(a), key(moe([7, 9, 7, 9], 16, 2)))

    def test_skew_splits_same_active_experts(self):
        self.assertNotEqual(
            key(moe([32] * 128, 512, 8)), key(moe([497] * 8 + [1] * 120, 512, 8))
        )

    def test_coarse_lane_paths_avoid_unnecessary_silu_keys(self):
        self.assertEqual(
            key(silu(4, 256, [[[1] * 8, 4]])), key(silu(4, 256, [[[32] * 8, 4]]))
        )

    def test_router_work_and_weights_are_preserved(self):
        import torch
        from doolyprof.tests.moe_routing_test import _MoE
        from doolyprof.profiler.moe_hook import force_moe_routing

        layer = _MoE(4, 2)
        calls = []
        weights = torch.tensor([[0.7, 0.3]]).repeat(16, 1)

        def native(hidden, logits, indices_type=None):
            calls.append(True)
            return weights, torch.zeros((16, 2), dtype=torch.int64)

        layer.router._compute_routing = native
        try:
            with force_moe_routing(
                layer, 16, 4, expert_counts=[9, 7, 9, 7], preserve_router_work=True
            ):
                w, ids = layer.router._compute_routing(torch.zeros(16, 8), None)
                self.assertIs(w, weights)
                self.assertEqual(ids.dtype, torch.int64)
                self.assertEqual(
                    torch.bincount(ids.flatten(), minlength=4).tolist(), [9, 7, 9, 7]
                )
                raise RuntimeError("test restoration")
        except RuntimeError:
            pass
        self.assertIs(layer.router._compute_routing, native)
        self.assertEqual(len(calls), 1)

    def test_exact_reconstruction(self):
        for n, k, c in [
            (16, 2, [9, 7, 9, 7]),
            (512, 8, [497] * 8 + [1] * 120),
            (1, 2, [1, 1, 0, 0]),
        ]:
            ids = expert_ids_from_counts(c, n, k)
            self.assertTrue(all(len(set(x)) == k for x in ids))
            got = collections.Counter(e for row in ids for e in row)
            self.assertEqual([got[i] for i in range(len(c))], c)

    def test_no_unvalidated_workload_scaling(self):
        r = moe([497] * 8 + [1] * 120, 512, 8)
        self.assertEqual(replay_moe_counts(r, 512), r["recipe"]["counts"])
        for n in [1, 2, 3, 8, 17, 128, 257, 1024]:
            with self.assertRaises(ValueError):
                replay_moe_counts(r, n)

    def test_fail_closed(self):
        r = moe([9, 7, 9, 7], 16, 2)
        bad = copy.deepcopy(r)
        bad["key"]["block_m"] = 999
        with self.assertRaises(ValueError):
            validate(bad)
        for c in [[True, 1], [3, 1], [-1, 5]]:
            with self.assertRaises(ValueError):
                moe(c, 2, 2)
        for h in [[], [[[33] * 8, 1]], [[[0] * 8, 2]], [[[0] * 8, -1]]]:
            with self.assertRaises(ValueError):
                silu(1, 256, h)


class SiLUObservationTests(unittest.TestCase):
    """Synthetic CPU contracts; native GPU evidence is reported separately."""

    def test_dense_fast_path_preserves_existing_record_and_input(self):
        import torch
        from doolyprof.profiler.input_regimes import observe_silu

        for dtype in (torch.float16, torch.bfloat16):
            for width in (1536, 4864, 8192):
                x = torch.full((4, width * 2), 0.5, dtype=dtype)
                before = x.clone()
                self.assertEqual(
                    observe_silu(x), silu(4, width, [[[0] * 8, 4 * width // 256]])
                )
                self.assertTrue(torch.equal(before, x))
                x[:, width:].zero_()
                self.assertEqual(observe_silu(x), observe_silu(before))

    def test_zero_branch_keeps_component_identity_and_warp_presence(self):
        import torch
        from doolyprof.profiler.input_regimes import observe_silu

        x = torch.ones((2, 512), dtype=torch.float16)
        x[0, 0] = 0
        x[1, 1] = 0
        before = x.clone()
        self.assertEqual(
            observe_silu(x),
            silu(
                2, 256, [[[32, 0, 0, 0, 0, 0, 0, 0], 1], [[0, 32, 0, 0, 0, 0, 0, 0], 1]]
            ),
        )
        self.assertTrue(torch.equal(before, x))

    def test_invalid_activation_domain_still_fails_closed(self):
        import torch
        from doolyprof.profiler.input_regimes import observe_silu

        for dtype in (torch.float16, torch.bfloat16):
            for value in (float("nan"), float("inf"), -float("inf"), 81, -81):
                x = torch.ones((1, 512), dtype=dtype)
                x[0, 0] = value
                with self.assertRaisesRegex(ValueError, "value domain"):
                    observe_silu(x)
        x = torch.ones((1, 512), dtype=torch.bfloat16)
        x[0, 0] = 1e-40
        with self.assertRaisesRegex(ValueError, "value domain"):
            observe_silu(x)


class IntegrationTests(unittest.TestCase):
    def test_schema_and_sqlite_reuse_follow_work_key_not_recipe(self):
        import json, sqlite3, tempfile
        from pathlib import Path
        from doolyprof.tests.execution_fingerprint_test import info
        from doolyprof.profiler.module import ModuleInfo, ModuleComparator
        from doolyprof.profiler.execution import with_input_regime
        from doolyprof.profiler.shapes import KEY_FIELDS
        from unittest.mock import patch

        with patch.dict(
            "os.environ", DOOLY_EXECUTION_FINGERPRINT="1"
        ), tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "p.db"
            with sqlite3.connect(db) as c:
                c.execute(
                    "CREATE TABLE results(signature_hash TEXT,device TEXT,engine TEXT,"
                    + ",".join(KEY_FIELDS)
                    + ")"
                )
            for counts, expected in [
                ([32] * 128, True),
                ([32] * 128, False),
                ([497] * 8 + [1] * 120, True),
                ([1] * 120 + [497] * 8, False),
            ]:
                m = info()
                m.input_regime = None
                m.execution_key()
                r = moe(counts, 512, 8)
                m.execution_fingerprint = with_input_regime(m.execution_fingerprint, r)
                m.input_regime = r
                self.assertEqual(m.execution_key()[0], "execution-v3")
                loaded = ModuleInfo.from_dict(json.loads(json.dumps(m.to_dict())))
                self.assertEqual(m.execution_key(), loaded.execution_key())
                selected, ops = ModuleComparator().prune_overlaps(
                    [[(m, None)]], ["model"], str(db), device="gpu", engine="engine"
                )
                self.assertEqual(bool(selected["model"]), expected)
                if expected:
                    with sqlite3.connect(db) as c:
                        c.execute(
                            "INSERT INTO results VALUES (?,?,?,"
                            + ",".join(["NULL"] * len(KEY_FIELDS))
                            + ")",
                            (ops["model"][0][2], "gpu", "engine"),
                        )
            bad = ModuleInfo.from_dict(m.to_dict())
            bad.input_regime = moe([32] * 128, 512, 8)
            with self.assertRaises(ValueError):
                bad.execution_key()

    def test_observed_only_grid_and_no_legacy_mutation(self):
        from doolyprof.tests.execution_fingerprint_test import info
        from doolyprof.profiler.input_generator import InputGenerator

        m = info()
        m.input_regime = moe([497] * 8 + [1] * 120, 512, 8)
        generator = InputGenerator(m, max_num_token=1024)
        self.assertEqual(
            generator.prepare_inputs("vidur"),
            [dict(num_tokens=512, num_requests=1)],
        )

    def test_trace_dedup_preserves_recipe_with_fingerprint(self):
        import os
        from unittest.mock import patch
        from doolyprof.tests.execution_fingerprint_test import info
        from doolyprof.profiler.execution import with_input_regime
        from doolyprof.profiler.trace import TraceParser

        with patch.dict(os.environ, DOOLY_EXECUTION_FINGERPRINT="1"):
            m = info()
            m.execution_key()
            m.input_regime = moe([32] * 128, 512, 8)
            m.execution_fingerprint = with_input_regime(
                m.execution_fingerprint, m.input_regime
            )
            dedup = TraceParser._deduplicate_module_infos([m])[0]
            self.assertEqual(dedup.input_regime, m.input_regime)
            self.assertEqual(dedup.execution_key(), m.execution_key())

    def test_graph_requirement_blocks_silent_timer_fallback(self):
        import ast, types
        from pathlib import Path
        from typing import Callable, List

        tree = ast.parse(
            (Path(__file__).parents[1] / "profiler/profiler.py").read_text()
        )
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Profiler"
        )
        fn = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_profile_with_batched_cuda_graph"
        )
        fn.decorator_list = []

        def failed_capture(graph):
            raise RuntimeError("synthetic capture failure")

        fake = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                synchronize=lambda: None,
                CUDAGraph=lambda: object(),
                graph=failed_capture,
            )
        )
        ns = {"torch": fake, "Callable": Callable, "List": List}
        exec(
            compile(
                ast.Module(body=[fn], type_ignores=[]),
                "<native timer contract>",
                "exec",
            ),
            ns,
        )
        obj = types.SimpleNamespace(_profile_standard=lambda *a: [99.0])
        self.assertEqual(ns[fn.name](obj, lambda: None), [99.0])
        with self.assertRaisesRegex(RuntimeError, "requires successful"):
            ns[fn.name](obj, lambda: None, require_graph=True)

    def test_diagnostic_work_removed_by_correlation(self):
        from doolyprof.tracer import input_work_capture as cap

        record = silu(1, 256, [[[0] * 8, 1]])
        cap._RECORDS[123] = record
        events = [
            dict(
                cat="user_annotation",
                name="DOOLY_INPUT_ANALYSIS",
                ts=10,
                dur=10,
                pid=1,
                tid=2,
            ),
            dict(
                cat="cpu_op",
                name="summary",
                ts=11,
                dur=5,
                pid=1,
                tid=2,
                args={"External id": 7},
            ),
            dict(
                cat="kernel",
                name="diagnostic",
                ts=500,
                dur=10,
                pid=9,
                tid=3,
                args={"External id": 7},
            ),
            dict(
                cat="kernel",
                name="real",
                ts=501,
                dur=10,
                pid=9,
                tid=3,
                args={"External id": 8},
            ),
            dict(
                cat="user_annotation",
                name="MODULE: SiluAndMul DOOLY_REGIME_ID:123",
                ts=1,
                dur=5,
                pid=1,
                tid=2,
            ),
        ]
        result = cap.finalize_trace(dict(traceEvents=events))
        self.assertEqual(
            [e["name"] for e in result["traceEvents"]], ["real", "MODULE: SiluAndMul"]
        )
        self.assertEqual(
            result["traceEvents"][-1]["args"]["dooly_input_regime"], record
        )

    def test_unreplayable_child_requires_parent(self):
        from doolyprof.profiler.input_regimes import parent_record, validate

        r = parent_record([silu(1, 256, [[[0] * 8, 1]])])
        validate(r)
        from doolyprof.tests.execution_fingerprint_test import info
        from doolyprof.profiler.input_generator import InputGenerator

        m = info()
        m.input_regime = r
        with self.assertRaises(ValueError):
            InputGenerator(m).prepare_inputs("vidur")


class AliasTests(unittest.TestCase):
    def test_silu_uniform_pair_permutations_share_only_their_class(self):
        import torch
        from doolyprof.profiler.input_regimes import (
            observe_silu,
            key,
            apply_silu_recipe,
        )

        records = []
        for mask in (15, 240, 85, 170):
            x = torch.full((4, 3072), 0.375, dtype=torch.bfloat16)
            for j in range(8):
                if mask & (1 << j):
                    x[:, j:1536:8] = 0
            before = x.clone()
            record = observe_silu(x)
            self.assertTrue(torch.equal(x, before))
            self.assertTrue(record["recipe"]["uniform_pairs"])
            replay = torch.ones_like(x)
            apply_silu_recipe(replay, record)
            self.assertEqual(key(observe_silu(replay)), key(record))
            records.append(record)
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[2], records[3])
        self.assertNotEqual(key(records[0]), key(records[2]))

    def test_silu_partial_lanes_and_mixed_spatial_masks_remain_exact(self):
        import torch
        from doolyprof.profiler.input_regimes import observe_silu, key

        sparse = torch.ones((4, 3072), dtype=torch.float16)
        for j in range(4):
            sparse[:, j:1536:256] = 0
        self.assertNotIn("uniform_pairs", observe_silu(sparse)["recipe"])
        mixed = torch.ones_like(sparse)
        mixed[:2, :1536].reshape(2, -1, 8)[:, :, :4] = 0
        mixed[2:, :1536].reshape(2, -1, 8)[:, :, 4:] = 0
        self.assertNotIn("uniform_pairs", observe_silu(mixed)["recipe"])
        dense = torch.ones_like(sparse)
        self.assertNotEqual(key(observe_silu(sparse)), key(observe_silu(dense)))

    def test_silu_untested_wide_rows_and_mixed_pair_layout_stay_legacy(self):
        import torch
        from doolyprof.profiler.input_regimes import observe_silu

        for n, expected in ((32, True), (33, False)):
            x = torch.ones((n, 16384), dtype=torch.float16)
            for j in range(4):
                x[:, j:8192:8] = 0
            self.assertEqual(
                observe_silu(x)["recipe"].get("uniform_pairs", False), expected
            )
        x = torch.ones((4, 3072), dtype=torch.float16)
        for j in (3, 5, 6, 7):  # Rejected unrestricted four-component class.
            x[:, j:1536:8] = 0
        self.assertNotIn("uniform_pairs", observe_silu(x)["recipe"])

    def test_legacy_uniform_silu_recipe_keeps_its_original_key(self):
        import torch
        from doolyprof.profiler.input_regimes import (
            observe_silu,
            key,
            apply_silu_recipe,
        )

        x = torch.ones((4, 3072), dtype=torch.float16)
        x[:, :1536].reshape(4, -1, 8)[:, :, :4] = 0
        old = observe_silu(x, uniform_pair_alias=False)
        new = observe_silu(x)
        self.assertNotEqual(key(old), key(new))
        reconstructed = torch.ones_like(x)
        apply_silu_recipe(reconstructed, old)
        self.assertEqual(
            key(observe_silu(reconstructed, uniform_pair_alias=False)), key(old)
        )

    @staticmethod
    def counts(extra):
        n = 276
        q, r = divmod(n * 8, 128)
        counts = [q + int(i < r) for i in range(128)]
        for i in range(extra):
            need = 33 - counts[i]
            counts[i] = 33
            for j in range(extra, 128):
                amount = min(need, counts[j] - 1)
                counts[j] -= amount
                need -= amount
                if not need:
                    break
        return counts

    def test_moe_bucket_reuses_nearby_tiles_but_preserves_exact_recipe(self):
        from doolyprof.profiler.input_regimes import (
            moe_record_from_counts,
            key,
            replay_moe_counts,
        )

        a = moe_record_from_counts(self.counts(1), 276, 8, tile_bucket_size=4)
        b = moe_record_from_counts(self.counts(3), 276, 8, tile_bucket_size=4)
        c = moe_record_from_counts(self.counts(4), 276, 8, tile_bucket_size=4)
        self.assertEqual(key(a), key(b))
        self.assertNotEqual(key(a), key(c))
        self.assertEqual(replay_moe_counts(a, 276), self.counts(1))
        self.assertEqual(replay_moe_counts(b, 276), self.counts(3))
        old = moe_record_from_counts(self.counts(1), 276, 8)
        self.assertNotEqual(key(old), key(a))

    def test_moe_bucket_rejects_inactive_experts_and_small_rows(self):
        from doolyprof.profiler.input_regimes import moe_record_from_counts

        partial = [32] * 128
        partial[0], partial[1] = 0, 64
        with self.assertRaisesRegex(ValueError, "all-active"):
            moe_record_from_counts(partial, 512, 8, tile_bucket_size=4)
        # Legacy records remain accepted; no blanket rewrite of old data.
        moe_record_from_counts(partial, 512, 8)
        with self.assertRaisesRegex(ValueError, "all-active"):
            moe_record_from_counts([2] * 128, 32, 8, tile_bucket_size=4)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            moe_record_from_counts(self.counts(1), 276, 8, tile_bucket_size=8)

    @staticmethod
    def partial_counts(active):
        total_tiles, n, block = 131, 276, 32
        tiles = [
            total_tiles // active + int(i < total_tiles % active) for i in range(active)
        ]
        counts = [(t - 1) * block + 1 for t in tiles]
        remaining = n * 8 - sum(counts)
        for i, t in enumerate(tiles):
            amount = min(remaining, min(t * block, n) - counts[i])
            counts[i] += amount
            remaining -= amount
        assert not remaining
        return counts + [0] * (128 - active)

    def test_partial_moe_nearby_active_counts_share_without_crossing_work_classes(self):
        from doolyprof.profiler.input_regimes import (
            observe_moe_counts,
            moe_record_from_counts,
            key,
        )

        a = observe_moe_counts(self.partial_counts(124), 276, 8)
        b = observe_moe_counts(self.partial_counts(127), 276, 8)
        c = observe_moe_counts(self.partial_counts(89), 276, 8)
        self.assertEqual(key(a), key(b))
        self.assertNotEqual(key(a), key(c))
        self.assertEqual(a["key"]["total_tiles"], c["key"]["total_tiles"])
        self.assertEqual(a["key"]["active_expert_bucket_start"], 124)
        # The old tile-only identity merged these distinct active footprints.
        self.assertEqual(
            key(moe_record_from_counts(self.partial_counts(127), 276, 8)),
            key(moe_record_from_counts(self.partial_counts(89), 276, 8)),
        )

    def test_natural_moe_low_active_footprints_remain_exact(self):
        # Synthetic contract records; GPU timings are in the natural validation report.
        from doolyprof.profiler.input_regimes import (
            observe_moe_counts, moe_record_from_counts, key, validate,
        )

        for active in (64, 73, 75, 80, 95):
            record = observe_moe_counts(self.partial_counts(active), 276, 8)
            self.assertEqual(record["key"]["active_expert_bucket_size"], 1)
            self.assertEqual(record["key"]["active_expert_bucket_start"], active)
        low = [observe_moe_counts(self.partial_counts(a), 276, 8) for a in (73, 75)]
        self.assertNotEqual(key(low[0]), key(low[1]))
        high = [observe_moe_counts(self.partial_counts(a), 276, 8) for a in (96, 99)]
        self.assertEqual(key(high[0]), key(high[1]))
        self.assertEqual(high[0]["key"]["active_expert_bucket_size"], 4)
        # Old records retain their historical identity; new captures do not relabel them.
        old = [moe_record_from_counts(self.partial_counts(a), 276, 8,
                                     active_bucket_size=4) for a in (73, 75)]
        self.assertEqual(key(old[0]), key(old[1]))
        self.assertEqual(validate(old[0]), old[0])
        self.assertNotEqual(key(old[0]), key(low[0]))

    def test_small_moe_scope_remains_legacy_and_sparse_expert_sets_are_exact(self):
        from doolyprof.profiler.input_regimes import (
            observe_moe_counts,
            moe_record_from_counts,
        )

        small = [32] * 8 + [0] * 120
        self.assertEqual(
            observe_moe_counts(small, 32, 8), moe_record_from_counts(small, 32, 8)
        )
        sparse = observe_moe_counts([512] * 8 + [0] * 120, 512, 8)
        self.assertEqual(sparse["key"]["active_expert_bucket_size"], 1)
        self.assertEqual(sparse["key"]["active_expert_bucket_start"], 8)

    def test_alias_record_tampering_fails_validation(self):
        import copy
        from doolyprof.profiler.input_regimes import moe_record_from_counts, validate

        record = moe_record_from_counts(self.counts(1), 276, 8, tile_bucket_size=4)
        bad = copy.deepcopy(record)
        bad["key"]["tile_bucket_start"] += 4
        with self.assertRaises(ValueError):
            validate(bad)
        bad = copy.deepcopy(record)
        bad["recipe"]["tile_bucket_size"] = True
        with self.assertRaises(ValueError):
            validate(bad)


if __name__ == "__main__":
    unittest.main()
