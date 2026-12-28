"""Exercise an installed CUDA wheel without external solvers or files.

Run python -I tools/check_gpu.py. The checks concern arithmetic, counters and
restart on the current device. They do not establish physical convergence.
"""
from importlib.resources import files
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from maglanes.common import FieldReplay
from maglanes.ensemble import execute, inspect
from maglanes.ovf import read_m
from maglanes.physics import Fields, PhiloxNoise
from maglanes.pulse import DiskPulse, FilmPulse, disk_params, film_params


def require(ok, what):
    if not ok:
        raise RuntimeError(str(what))


def error(a, b):
    return float((a-b).abs().max())


def compare(n, dt, fine, temperature):
    """Compare the fused path against explicit fields, including high counters."""
    film = n >= 64
    count = 4
    h = (FilmPulse if film else DiskPulse)(n, count, dt, fine, temperature=temperature)
    d = [0., 3., 3.25, -1.]
    j = [0., -120e9, 2e12, -2e12] if film else [0., 72e9, -120e9, -72e9]
    keys = [(31200 << 48) | (index << 8) | 2 for index in range(count)]
    big = 2**32 + 397
    source = h.initial()
    h.bind(source, keys, d, j)
    h.capture()
    require(torch.equal(h.m, source), "capture consumed input")
    h.bind(source, keys, d, j, completed=big)
    h.advance(40)
    h.validate()
    target, last = h.m.clone(), h.noise.clone()
    h.bind(source, keys, d, j, completed=big)
    h.advance_eager(40)
    h.validate()
    require(torch.equal(target, h.m) and torch.equal(last, h.noise), "eager vs graph")
    # Resume at a non-chunk-aligned offset, permute rows and run the tail.
    h.bind(source, keys, d, j, completed=big)
    h.advance_eager(7)
    h.validate()
    h.bind(h.m.flip(0), keys[::-1], d[::-1], j[::-1], completed=big+7)
    h.advance_eager(33)
    h.validate()
    require(torch.equal(h.noise.flip(0), last), "offset after reorder")
    reorder = error(h.m.flip(0), target)
    # One explicit draw for each fine subinterval, no calls to the fused draw kernel.
    p = (film_params(n, d, j, h.aperture, temperature) if film
         else disk_params(n, d, j, temperature))
    f = Fields(p, h.demag, mask=h.support)
    ids = list(map(str, keys))
    replay = FieldReplay(f, ids, dt, start=big)
    rng = PhiloxNoise(keys, n, n)
    rng.reset_step(big * h.fold)
    tmp, ref = torch.empty_like(source), source.clone()
    for i in range(40):
        z = torch.zeros_like(source)
        for _ in range(h.fold):
            rng.draw(tmp)
            z += tmp
        z *= h.sigma / h.fold
        replay.step(ref, z, index=big+i, ids=ids)
    noise = error(last, z*h.support)
    integrated = error(target, ref)
    if not temperature:
        require(not last.any(), "thermal field at 0 K")
    result = dict(n=n, temperature=temperature, dt_as=dt, fine_as=fine, steps=40,
                  offset=big, width=count, eager_exact=True, reordered=reorder,
                  last_noise_T=noise, max_component=integrated)
    require(noise <= 1e-4 and max(integrated, reorder) <= 2e-5, result)
    return result


def grouped(tmp):
    """Vary grouping and widths with arbitrary remainders on the stage clocks."""
    manifest = tmp / "example.json"
    spec = json.loads(files("maglanes").joinpath("ensemble.json").read_text("utf8"))
    spec["study"] = 31201
    spec["rows"][1]["steps"] = [53, 83, 41]
    manifest.write_text(json.dumps(spec), encoding="utf-8")
    reports = []
    baseline = None
    for name, width, graph, order in (("one", 1, True, "input"), ("eager", 3, False, "input"),
                                      ("sorted", 3, True, "sorted"), ("bucket", 2, True, "bucket")):
        out = tmp / name
        record = execute(manifest, out, width=width, graph=graph, order=order)
        rows = inspect(out)
        require(len(rows) == 4 and len(record["outputs"]) == 12, "incomplete outputs")
        values = {key: read_m(out / key, (32, 32), (20e-9/32, 20e-9/32, 1e-9))
                  for key in record["outputs"]}
        if baseline is None:
            baseline = values
        peak = max(float(np.abs(values[k]-baseline[k]).max()) for k in values)
        reports.append(dict(name=name, width=width, graph=graph, order=order,
                            steps=record["trajectory_steps"], frames=len(values), peak=peak))
        require(peak <= 2e-5, reports[-1])
    return reports


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "an NVIDIA GPU and the CUDA extra are required")
    cases = [(16, 2500, 625, 300), (32, 625, 625, 300), (32, 5000, 625, 0),
             (64, 5000, 2500, 300), (128, 5000, 5000, 0), (256, 5000, 5000, 300)]
    report = dict(device=torch.cuda.get_device_name(), tests=[compare(*case) for case in cases])
    with tempfile.TemporaryDirectory() as path:
        report["ensemble"] = grouped(Path(path))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
