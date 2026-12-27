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


if __name__ == "__main__":
    unittest.main()
