from dataclasses import replace
import json
import unittest
from maglanes import Trajectory, manifest, manifest_csv, read_manifest, schedule


class TestManifest(unittest.TestCase):
    t = Trajectory(2**24 - 1, 65535, 255, 5000, 20000, (5000, 15000), '样品,"1"')
    study = 32767

    def test_full_range_and_roundtrip(self):
        self.assertEqual(self.t.key(self.study), 2**63 - 1)
        jobs = [self.t, replace(self.t, stage=254, parent=None)]
        for fmt, export in (("json", manifest), ("csv", manifest_csv)):
            text = export(jobs, self.study)
            self.assertIn("0x7fffffffffffffff", text)
            self.assertEqual(read_manifest(text, fmt=fmt), (self.study, tuple(jobs[::-1])))
            self.assertEqual(export(reversed(jobs), self.study), text)
            with self.assertRaises(ValueError):
                read_manifest(text.replace("0x7fffffffffffffff", "0x7ffffffffffffffe"), fmt=fmt)

    def test_minimum(self):
        task = Trajectory(0, 0, 0, 1, 1, ())
        self.assertEqual(task.key(0), 0)
        self.assertIn("0x0000000000000000", manifest([task], 0))
        self.assertEqual(list(schedule([task], 0, 2**40)), [(0, 0, task)])

    def test_invalid_ranges(self):
        for changes in (dict(stage=256), dict(repeat=True), dict(condition=2**24),
                        dict(condition=2.0), dict(stage=-1), dict(observe_as=(0,)),
                        dict(dt_as=1, end_as=2**63), dict(dt_as=False)):
            self.assertRaises(ValueError, replace, self.t, **changes)
        for bad in (32768, -1, True, 1.0):
            self.assertRaises(ValueError, self.t.key, bad)

    def test_duplicate_even_if_other_parameters_change(self):
        jobs = [self.t, replace(self.t, end_as=25000, parent="other")]
        self.assertRaises(ValueError, manifest_csv, jobs, self.study)
        self.assertRaises(ValueError, list, schedule(jobs, self.study, 1))

    def test_schema_and_corruption(self):
        text = manifest([self.t], self.study)
        row = json.loads(text)[0]
        for changes in (dict(key=2**63-1), dict(extra=1), dict(steps=4.0),
                        dict(study=True), dict(schema="v0"), dict(observe_as=None),
                        dict(dt_as=1000), dict(repeat=0)):
            with self.assertRaises(ValueError):
                read_manifest(json.dumps([{**row, **changes}]))
        for broken in ("[]", "null", "[1]", "[{}]", text.replace('{"schema"', '{"study":1,"schema"'),
                       json.dumps([row, row])):
            self.assertRaises(ValueError, read_manifest, broken)
        self.assertRaises(ValueError, read_manifest, text, fmt="csv")
        self.assertRaises(ValueError, read_manifest, text, fmt="jsonl")
        two = [row, json.loads(manifest([self.t], 3))[0]]
        self.assertRaises(ValueError, read_manifest, json.dumps(two))

    def test_parent_does_not_select_noise(self):
        fork = replace(self.t, repeat=65534)
        self.assertNotEqual(fork.key(2), self.t.key(2))
        self.assertEqual(self.t.key(2), replace(self.t, parent="specified").key(2))
        self.assertNotEqual(self.t.key(2), replace(self.t, stage=0).key(2))
