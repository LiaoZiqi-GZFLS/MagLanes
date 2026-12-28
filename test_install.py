import copy
from importlib.resources import files
import json
from pathlib import Path
import unittest

from maglanes.selfcheck import _compare


class InstallTest(unittest.TestCase):
    def test_supplied_examples(self):
        root = Path(__file__).parent / "examples"
        for file in ("pulse.json", "ensemble.json"):
            self.assertEqual(json.loads((root / file).read_text("utf-8")),
                             json.loads(files("maglanes").joinpath(file).read_text("utf-8")))

    def test_guard(self):
        for targets in json.loads(files("maglanes").joinpath("reference.json").read_text("utf-8")).values():
            rows = [dict(key=k, time_as=t, mz_region=r, mz_film=f) for k, t, r, f in targets]
            self.assertEqual(_compare(rows, targets, 2e-6), 0.)
            for field, x in (("key", ""), ("time_as", -1), ("mz_region", 0), ("mz_film", "nan")):
                bad = copy.deepcopy(rows)
                bad[0][field] = x
                with self.assertRaises(ValueError):
                    _compare(bad, targets, 2e-6)
            with self.assertRaises(ValueError):
                _compare(rows[:-1], targets, 2e-6)
