"""Protocol and result checks run without a scientific runtime."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from maglanes.film import (analyze, classify, example, hashes, identifiers,
                           read_protocol, rows_csv, summarize, timing, trajectories)
from maglanes.plan import manifest_csv


class FilmTest(unittest.TestCase):
    def setUp(self):
        self.p = read_protocol(example())

    def test_three_phase_clock(self):
        chains = trajectories(self.p)
        self.assertEqual(len(chains), 4)
        self.assertEqual(len({t.key(self.p["study"]) for chain in chains for t in chain}), 12)
        for chain in chains:
            records = [identifiers(self.p, t) for t in chain]
            self.assertEqual([r["time_as"] for r in records], [40000, 120000, 160000])
            self.assertEqual([r["accepted_steps"] for r in records], [8, 16, 8])
            self.assertEqual([r["J_A_per_m2"] for r in records],
                             [0, (1 if chain[0].condition == 1 else -1)*2e12, 0])
            self.assertEqual(chain[1].parent, chain[2].parent)
        self.p["conditions"].reverse()
        self.assertEqual(trajectories(self.p), chains)

    def test_invalid(self):
        for change in [
            {"conditions": [self.p["conditions"][0]]*2}, {"nx": 1}, {"temperature_K": -1},
            {"polarizer": [0, 0, 0]}, {"B_ext_T": [1, 2, float("inf")]}, {"polarization": 2},
            {"injection_radius_m": 2e-11}, {"injection_radius_m": 1e-6}, {"geometry": "disk"},
            {"study": 32768}, {"durations_as": [20, 30, 40]}, {"repeats": True},
            {"A_J_per_m": 0}, {"conditions": [{"id": 1, "J_A_per_m2": "1e12"}]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_protocol(json.dumps({**self.p, **change}))
        with self.assertRaises(ValueError):
            read_protocol('{"nx":16,' + example()[1:])

    def test_rejects_corrupt_or_incomplete(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = self.p
            (d/"film.json").write_text(example())
            jobs = [t for chain in trajectories(p) for t in chain]
            (d/"streams.csv").write_text(manifest_csv(jobs, p["study"]), newline="")
            rows = [dict(**identifiers(p, t), mz_region=0.7, mz_film=0.1, max_norm_error=1e-7)
                    for t in jobs]
            def save(data, status="complete"):
                (d/"endpoints.csv").write_text(rows_csv(data), newline="")
                (d/"run.json").write_text(json.dumps(dict(status=status, sha256=hashes(d))))
            save(rows)
            self.assertEqual(len(list(csv.DictReader(io.StringIO(analyze(d))))), 4)
            (d/"endpoints.csv").write_text("partial")
            with self.assertRaises(ValueError):
                analyze(d)
            for changed in (rows[:-1], rows[::-1], [rows[1], *rows[1:]],
                            [dict(rows[0], time_as=12), *rows[1:]],
                            [dict(rows[0], mz_region=float("nan")), *rows[1:]]):
                save(changed)
                with self.assertRaises(ValueError):
                    analyze(d)
            save(rows, "failed")
            with self.assertRaises(ValueError):
                analyze(d)


class DiskTest(unittest.TestCase):
    def setUp(self):
        self.p = read_protocol(example(disk=True))

    def test_geometry_and_masks(self):
        p = dict(self.p, nx=32, ny=32, cell_m=[0.625e-9, 0.625e-9, 1e-9],
                 readout_radius_m=5e-9, injection_radius_m=8e-9)
        self.assertEqual(p, read_protocol(json.dumps(p)))
        for change in ({"ny": 32}, {"nx": 32, "ny": 32}, {"diameter_m": 18e-9},
                       {"injection_radius_m": 11e-9}, {"readout_radius_m": 5e-12},
                       {"initial_direction": [0,0,-1]}, {"initial_direction": [0,0,0]},
                       {"schema": "maglanes/film-v1"}, {"dt_as": 4900}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_protocol(json.dumps({**self.p, **change}))

    def test_timing_and_replay(self):
        self.assertEqual(timing(self.p), "short-test")
        for ns in (5, 50):
            p = dict(self.p, durations_as=[10**9, ns*10**9, 2*10**9])
            full = trajectories(p)
            self.assertEqual(timing(p), f"1+{ns}+2 ns")
            self.assertEqual([t.steps for t in full[0]], [200000, 200000*ns, 400000])
            self.assertEqual([identifiers(p,t)["time_as"] for t in full[0]],
                             [10**9, (1+ns)*10**9, (3+ns)*10**9])
            self.assertEqual(trajectories(p, (2,1)), [full[-1]])
        for bad in ((1,2), (2,-1), [True,0], [1], "1,0"):
            with self.assertRaises(ValueError):
                trajectories(self.p, bad)

    def test_threshold_and_back_switch(self):
        self.assertFalse(classify(0., -0.7)["final_success"])
        self.assertTrue(classify(-0.7, -0.7001)["late_switch"])
        self.assertTrue(classify(-0.8, 0.71)["back_switch"])
        transition = classify(-0.8, 0.7)
        self.assertTrue(transition["lost_threshold"])
        self.assertFalse(transition["back_switch"])
        self.assertEqual(transition["final_state"], "intermediate")
        for x in (float("inf"), float("nan"), 2, None):
            with self.assertRaises(ValueError):
                classify(-1., x)

    def test_whole_magnet_not_region(self):
        p = self.p
        chain, = trajectories(p, (2, 1))
        rows = [dict(**identifiers(p,t), mz_region=0.99, mz_film=mag, max_norm_error=0)
                for t, mag in zip(chain, (0.8,0.7,-0.75))]
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "endpoints.csv").write_text(rows_csv(rows), newline="")
            result = summarize(d, p, [chain], replay=True)
        row, = csv.DictReader(io.StringIO(result))
        self.assertEqual(row["final_success"], "True")
        self.assertEqual(row["late_switch"], "True")
        self.assertEqual(row["replay"], "True")
        self.assertEqual(row["withdrawal_as"], "120000")
        self.assertEqual(row["final_as"], "160000")
