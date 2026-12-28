"""Unfused film and disk experiments. No kernel cache or source checkout."""
from importlib import metadata
import json
from pathlib import Path
import platform
from time import perf_counter

from .film import DISK, trajectories, identifiers, rows_csv, hashes, summarize, timing
from .plan import manifest_csv
from . import __version__


def _backend():
    try:
        import torch
        from . import physics
    except ImportError as exc:
        raise RuntimeError("Install NumPy and PyTorch with maglanes[physics] to run simulations") from exc
    return torch, physics, physics.ID


def aperture(torch, p, device):
    # Evaluate the geometric test once in FP64 at the cell centres.
    x = (torch.arange(p["nx"], dtype=torch.float64) - (p["nx"]-1)/2) * p["cell_m"][0]
    y = (torch.arange(p["ny"], dtype=torch.float64) - (p["ny"]-1)/2) * p["cell_m"][1]
    mask = (x[:, None].square() + y[None, :].square()) < p["injection_radius_m"]**2
    if not mask.any():
        raise ValueError("empty aperture")
    return mask.to(device)


def parameters(backend, p, device, jobs, mask):
    currents = [identifiers(p, t)["J_A_per_m2"] for t in jobs]
    return backend.SimParams(
        B=len(jobs), NX=p["nx"], NY=p["ny"], cellsize=tuple(p["cell_m"]), device=device,
        msat=p["Ms_A_per_m"], aex=p["A_J_per_m"], ku1=p["Ku_J_per_m3"], alpha=p["alpha"],
        dind=p["D_J_per_m2"], temp=p["temperature_K"], b_ext=p["B_ext_T"],
        j_amp=currents, j_mask=mask[None, None], fixed_layer=p["polarizer"],
        pol=p["polarization"], sot_lambda=1., eps_prime=0.).build()


def observe(torch, m, mask, support=None):
    """Equal cell volumes. Vacuum never enters either magnetic average."""
    mz = m[:, 2].double()
    norm = m.norm(dim=1)
    if support is None:
        whole = mz.mean(dim=(1, 2))
    else:
        if torch.count_nonzero(m[:, :, ~support]):
            raise FloatingPointError("nonzero disk exterior")
        whole = mz[:, support].mean(dim=1)
        norm = norm[:, support]
    values = torch.stack((mz[:, mask].mean(dim=1), whole,
                          norm.sub(1).abs().flatten(1).amax(dim=1)), dim=1)
    if not torch.isfinite(values).all() or (values[:, 2] > 2e-6).any():
        raise FloatingPointError("invalid corrected endpoint")
    return values.tolist()


def simulate(p, folder, device, width, *, update_rule="stock", only=None):
    started = perf_counter()
    torch, backend, version = _backend()
    from .heun import HeunBatch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available, try --device cpu")
    if device not in ("cuda", "cpu") or type(width) is not int or width < 1:
        raise ValueError("invalid device or width")
    if update_rule not in ("original", "stock"):
        raise ValueError("unknown Heun update rule")
    chains = trajectories(p, only)
    disk = p["schema"] == DISK
    folder = Path(folder)
    record = dict(status="started", device=device, width=width, python=platform.python_version(),
                  implementation="unfused-HeunBatch-torch-Philox", backend=version,
                  schema=p["schema"], update_rule=update_rule, only=only,
                  planned=len(chains), timing=timing(p), prepared_independently=True,
                  maglanes=__version__, torch=torch.__version__,
                  numpy=metadata.version("numpy"), demag_cache=False, stage_times=[])
    folder.mkdir()

    def save():
        content = json.dumps(record, indent=2, allow_nan=False)
        temp = folder / "run.tmp"
        temp.write_text(content+"\n", encoding="utf-8")
        temp.replace(folder / "run.json")

    def now():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    try:
        save()
        (folder/"film.json").write_text(json.dumps(p, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        (folder/"streams.csv").write_text(
            manifest_csv([t for row in chains for t in row], p["study"]), encoding="utf-8", newline="")
        if device == "cuda":
            record["gpu"] = torch.cuda.get_device_name()
            torch.cuda.reset_peak_memory_stats()
        record["threads"] = torch.get_num_threads()
        support = None
        if disk:
            import numpy as np
            from .disk import DiskFields, disk_mask

            def circle(diameter):
                return disk_mask(p["nx"], p["ny"], p["cell_m"], diameter, device=device)

            support = circle(p["diameter_m"])
            injection = circle(2*p["injection_radius_m"]) & support
            readout = circle(2*p["readout_radius_m"]) & support
            record.update(magnetic_cells=support.sum().item(),
                          frame_order=["trajectory", "stage", "component", "x", "y"])
            shape = (len(chains), 3, 3, p["nx"], p["ny"])
            frames = np.lib.format.open_memmap(folder/"frames.npy", mode="w+", dtype="<f4", shape=shape)
            direction = torch.tensor(p["initial_direction"], dtype=torch.float64)
            direction = (direction/direction.norm()).to(device=device, dtype=torch.float32)
        else:
            injection = readout = aperture(torch, p, device)
            record["magnetic_cells"] = p["nx"]*p["ny"]
        record["region_cells"] = readout.sum().item()
        record["injection_cells"] = injection.sum().item()
        before = now()
        demag = backend.DemagFFT(p["nx"], p["ny"], tuple(p["cell_m"]), accuracy=6.,
                                 device=device, fused_mul=False, kernel_cache=None)
        record["demag_build_s"] = now() - before
        endpoints = []
        with torch.no_grad():
            for base in range(0, len(chains), width):
                rows = chains[base:base+width]
                state = torch.zeros((len(rows), 3, p["nx"], p["ny"]), device=device, dtype=torch.float32)
                if disk:
                    state.copy_(direction[:, None, None] * support)
                else:
                    state[:, 2] = 1.
                for jobs in zip(*rows):
                    record["active_keys"] = [identifiers(p, t)["key"] for t in jobs]
                    before = now()
                    params = parameters(backend, p, device, jobs, injection)
                    fields = (DiskFields(params, demag, support) if disk else
                              backend.Fields(params, demag, fused=False))
                    batch = HeunBatch(fields, jobs, p["study"], update_rule=record["update_rule"])
                    ready = now()
                    for _ in range(jobs[0].steps):
                        batch.step(state)
                    advanced = now()
                    if batch.completed != tuple(t.steps for t in jobs):
                        raise RuntimeError("stage clock mismatch")
                    for t, (region, film, err) in zip(jobs, observe(torch, state, readout, support)):
                        endpoints.append(dict(**identifiers(p, t), mz_region=region, mz_film=film,
                                              max_norm_error=err))
                    if disk:
                        frames[base:base+len(rows), jobs[0].stage] = state.cpu().numpy()
                    record["stage_times"].append(dict(keys=record["active_keys"],
                        setup_s=ready-before, advance_s=advanced-ready, observe_s=now()-advanced))
        if disk:
            frames.flush()
            del frames
        ends = sorted(endpoints, key=lambda e: (e["condition"], e["repeat"], e["time_as"]))
        (folder / "endpoints.csv").write_text(rows_csv(ends), encoding="utf-8", newline="")
        if disk:
            outcomes = summarize(folder, p, chains, replay=only is not None)
            (folder / "outcomes.csv").write_text(outcomes, encoding="utf-8", newline="")
        if device == "cuda":
            record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        record["sha256"] = hashes(folder, disk=disk)
        record.pop("active_keys", None)
        record.update(status="complete", completed=len(chains), elapsed_s=now()-started)
        save()
    except Exception as exc:
        # A batched step can fail before a row is identifiable. The active
        # keys are candidates for diagnosis, never counts of failed switches.
        record.update(status="failed", error=type(exc).__name__,
                      failure_kind="numerical" if isinstance(exc, FloatingPointError) else "execution",
                      elapsed_s=perf_counter()-started)
        save()
        raise
