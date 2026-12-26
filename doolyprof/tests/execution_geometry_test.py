"""Versioned launch geometry, compatibility and production cache decisions."""
import copy
import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from doolyprof.profiler.execution import canonical_json
from doolyprof.profiler.module import ModuleComparator, ModuleInfo
from doolyprof.profiler.shapes import KEY_FIELDS
from doolyprof.tests.execution_fingerprint_test import attach, event, info, signature


class GeometryTest(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, DOOLY_EXECUTION_FINGERPRINT="1")
        environment.start()
        self.addCleanup(environment.stop)

    def launch(self, grid=None, block=None):
        module = info()
        launcher = next(iter(module.anchor.children.values()))
        kernel = next(iter(launcher.children.values()))
        if grid is not None:
            kernel.args["grid"] = grid
        if block is not None:
            kernel.args["block"] = block
        return module

    def test_grid_and_block_change_signature(self):
        baseline = self.launch([8, 1, 1], [128, 1, 1])
        larger_grid = self.launch([16, 1, 1], [128, 1, 1])
        larger_block = self.launch([8, 1, 1], [256, 1, 1])
        self.assertNotEqual(signature(baseline), signature(larger_grid))
        self.assertNotEqual(signature(baseline), signature(larger_block))

    def test_same_symbol_retains_each_launch_geometry(self):
        module = self.launch([8, 1, 1], [128, 1, 1])
        launcher = next(iter(module.anchor.children.values()))
        symbol = next(iter(launcher.children.values())).name
        attach(launcher, event(symbol, "kernel", ts=200, grid=[16, 1, 1],
                               block=[128, 1, 1], stream=7))
        module.execution_key()
        launches = module.execution_fingerprint["streams"][0]
        self.assertEqual([item["grid"] for item in launches], [[8, 1, 1], [16, 1, 1]])
        from doolyprof.profiler.trace import TraceParser
        first = self.launch([16, 1, 1], [128, 1, 1])
        second = self.launch([8, 1, 1], [128, 1, 1])
        self.assertEqual(len(TraceParser._deduplicate_module_infos([first, second])), 2)

    def test_missing_differs_from_present(self):
        self.assertNotEqual(signature(self.launch()),
                            signature(self.launch([8, 1, 1], [128, 1, 1])))

    def test_serialization_and_legacy_namespace(self):
        module = self.launch([8, 1, 1], [128, 1, 1])
        expected = signature(module)
        loaded = ModuleInfo.from_dict(json.loads(json.dumps(module.to_dict())))
        self.assertEqual(expected, signature(loaded))
        self.assertEqual(module.execution_key()[0], "execution-v2")
        legacy = copy.deepcopy(module.execution_fingerprint)
        legacy["schema_version"] = 1
        for stream in legacy["streams"]:
            for item in stream:
                item.pop("grid", None)
                item.pop("block", None)
        legacy.pop("sha256")
        legacy["sha256"] = hashlib.sha256(canonical_json(legacy).encode()).hexdigest()
        loaded.execution_fingerprint = legacy
        self.assertEqual(loaded.execution_key()[0], "execution-v1")
        self.assertNotEqual(expected, signature(loaded))

    def test_real_comparator_schedules_only_changed_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "profile.db"
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE results(signature_hash TEXT, device TEXT, "
                                   "engine TEXT, " + ",".join(KEY_FIELDS) + ")")
            for grid, expected in [(8, True), (8, False), (16, True),
                                   (16, False), (8, False)]:
                module = self.launch([grid, 1, 1], [128, 1, 1])
                selected, operations = ModuleComparator().prune_overlaps(
                    [[(module, None)]], ["control"], str(database),
                    device="gpu", engine="engine")
                self.assertEqual(bool(selected["control"]), expected)
                if expected:
                    with sqlite3.connect(database) as connection:
                        connection.execute(
                            "INSERT INTO results VALUES (?,?,?,?," +
                            ",".join(["NULL"] * (len(KEY_FIELDS) - 1)) + ")",
                            (operations["control"][0][2], "gpu", "engine", 512))


if __name__ == "__main__":
    unittest.main()
