"""Small end-to-end installation test. No GPU, input downloads or saved cache."""
import csv
import json
import math
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from .film import analyze, example, read_protocol
from .simulate import simulate


def _compare(rows, expected, atol):
    if len(rows) != 12 or len(expected) != len(rows):
        raise ValueError("expected 12 stage endpoints")
    maximum = 0.
    for row, (key, t, region, whole) in zip(rows, expected):
        if row["key"] != key or int(row["time_as"]) != t:
            raise ValueError(f"identity or time mismatch for {key}")
        for column, target in (("mz_region", region), ("mz_film", whole)):
            error = abs(float(row[column]) - target)
            if not math.isfinite(error) or error > atol:
                raise ValueError(f"{key} {column} error {error} exceeds {atol}")
            maximum = max(maximum, error)
    return maximum


def check():
    """Return metrics or raise if computed samples disagree with the CPU fixtures."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("install the physics extra for self-check") from exc
    targets = json.loads(files("maglanes").joinpath("reference.json").read_text("utf-8"))
    threads = torch.get_num_threads()
    atol = 2e-6
    try:
        torch.set_num_threads(1)
        results = {}
        with TemporaryDirectory(prefix="maglanes-") as tmp:
            for name in ("film", "disk"):
                folder = Path(tmp) / name
                simulate(read_protocol(example(disk=name == "disk")), folder, "cpu", 2)
                if json.loads((folder / "run.json").read_text("utf-8"))["update_rule"] != "stock":
                    raise ValueError("unexpected arithmetic order")
                analyze(folder)
                with (folder / "endpoints.csv").open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                results[name] = _compare(rows, targets[name], atol)
        return {"status": "ok", "device": "cpu", "endpoints": 24,
                "mz_abs_tolerance": atol, "max_mz_error": results}
    finally:
        torch.set_num_threads(threads)
