"""Plan single-layer rectangle and disk experiments with the standard library.

Both schemas use Slonczewski lambda=1, secondary torque=0 and TOP position.
Time is local in a Trajectory and absolute in endpoint output.
"""
import csv
import hashlib
import io
import json
import math
from importlib.resources import files

from .plan import Trajectory, _unique, manifest_csv, validate

STAGES = ("prepare", "drive", "relax")
OBSERVATIONS = ("mz_region", "mz_film", "max_norm_error")
DISK = "maglanes/disk-v1"
FILM = "maglanes/film-v1"


def example(*, disk=False):
    name = "disk.json" if disk else "film.json"
    return files("maglanes").joinpath(name).read_text(encoding="utf-8")


def _finite(x):
    return type(x) in (int, float) and abs(x) <= 3.4e38 and math.isfinite(x)


def read_protocol(text):
    p = json.loads(text, object_pairs_hook=_unique)
    if type(p) is not dict or p.get("schema") not in (FILM, DISK):
        raise ValueError("expected film-v1 or disk-v1 protocol")
    disk = p["schema"] == DISK
    if p.keys() != json.loads(example(disk=disk)).keys():
        raise ValueError("unexpected protocol fields, see maglanes example [--disk]")
    for key in ("nx", "ny", "repeats", "dt_as"):
        if type(p[key]) is not int or p[key] <= 0:
            raise ValueError(f"positive integer required for {key}")
    if p["repeats"] > 1 << 16 or min(p["nx"], p["ny"]) < 2:
        raise ValueError("invalid repeat count or film size")
    vectors = ["cell_m", "polarizer", "B_ext_T", "durations_as"]
    if disk:
        vectors.append("initial_direction")
    for key in vectors:
        xyz = p[key]
        if type(xyz) is not list or len(xyz) != 3 or not all(map(_finite, xyz)):
            raise ValueError(f"expected three finite values for {key}")
    for key in ("alpha", "temperature_K", "Ms_A_per_m", "A_J_per_m", "D_J_per_m2",
                "Ku_J_per_m3", "polarization", "injection_radius_m"):
        if not _finite(p[key]):
            raise ValueError(f"expected finite value for {key}")
    if (min(p["cell_m"]) <= 0 or min(p["alpha"], p["temperature_K"]) < 0
            or min(p["Ms_A_per_m"], p["A_J_per_m"]) <= 0
            or not 0 <= p["polarization"] <= 1
            or abs(math.hypot(*p["polarizer"]) - 1) > 1e-6):
        raise ValueError("invalid material, temperature, polarizer or cell size")
    nx, ny = p["nx"], p["ny"]
    cx, cy, _ = p["cell_m"]
    if disk:
        # One supported size family. Treat the raster as whole magnetic
        # cells, including centres which lie exactly on the circle.
        if (nx not in (16, 32) or nx != ny or p["diameter_m"] != 2e-8
                or p["cell_m"] != [2e-8/nx, 2e-8/ny, 1e-9]):
            raise ValueError("disk-v1 requires a 20 nm disk on a 16 or 32 square mesh, 1 nm thick")
        if math.hypot(*p["initial_direction"]) == 0 or p["initial_direction"][2] <= 0:
            raise ValueError("supply a nonzero initial direction with positive z")
        for key in ("injection_radius_m", "readout_radius_m"):
            if not _finite(p[key]) or not math.hypot(cx, cy) <= 2*p[key] <= p["diameter_m"]:
                raise ValueError(f"empty or out-of-disk {key}")
    elif not (math.hypot((1 - nx % 2)*cx, (1 - ny % 2)*cy)
              < 2*p["injection_radius_m"] <= min(nx*cx, ny*cy)):
        raise ValueError("empty or out-of-film circular aperture")
    if type(p["conditions"]) is not list or not p["conditions"]:
        raise ValueError("at least one condition required")
    seen = set()
    for row in p["conditions"]:
        if (type(row) is not dict or row.keys() != {"id", "J_A_per_m2"}
                or not _finite(row["J_A_per_m2"]) or type(row["id"]) is not int
                or row["id"] in seen):
            raise ValueError("each current needs a unique integer condition ID")
        seen.add(row["id"])
        for stage in range(3):
            job(p, row["id"], 0, stage).key(p["study"])
    return p


def job(p, condition, repeat, stage):
    end = p["durations_as"][stage]
    parent = f"{p['study']}/{condition}/{repeat}/prepare" if stage else None
    return Trajectory(condition, repeat, stage, p["dt_as"], end, (end,), parent)


def trajectories(p, only=None):
    """One tuple per independent preparation. Execute each tuple in order."""
    table = [tuple(job(p, c["id"], r, stage) for stage in range(3))
             for c in sorted(p["conditions"], key=lambda c: c["id"]) for r in range(p["repeats"])]
    validate((t for row in table for t in row), p["study"])
    if only is not None:
        if (not isinstance(only, (tuple, list)) or len(only) != 2
                or any(type(x) is not int for x in only)):
            raise ValueError("supply a condition and repeat to replay")
        table = [row for row in table if row[0].identity[:2] == tuple(only)]
        if not table:
            raise ValueError("condition and repeat not found")
    return table


def identifiers(p, t):
    current = next(c["J_A_per_m2"] for c in p["conditions"] if c["id"] == t.condition)
    return dict(study=p["study"], condition=t.condition, repeat=t.repeat,
                parent=t.parent or "", stage=STAGES[t.stage], key=f"0x{t.key(p['study']):016x}",
                accepted_steps=t.steps, time_as=sum(p["durations_as"][:t.stage+1]),
                J_A_per_m2=current if t.stage == 1 else 0)


def rows_csv(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def hashes(folder, *, disk=False):
    names = ["film.json", "streams.csv", "endpoints.csv"]
    if disk:
        names.extend(("frames.npy", "outcomes.csv"))
    result = {}
    for name in names:
        h = hashlib.sha256()
        with (folder / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        result[name] = h.hexdigest()
    return result


def classify(drive_mz, final_mz):
    """Classify two whole-magnet endpoints. No assumptions about the path."""
    if not all(_finite(x) and abs(x) <= 1+2e-6 for x in (drive_mz, final_mz)):
        raise ValueError("invalid disk average, no switching classification")
    switched = drive_mz < -0.7
    success = final_mz < -0.7
    positive = final_mz > 0.7
    return dict(switched_at_withdrawal=switched, final_success=success,
                final_state="negative" if success else "positive" if positive else "intermediate",
                lost_threshold=switched and not success, back_switch=switched and positive,
                late_switch=not switched and success)


def timing(p):
    """The exact literature pulse times alone do not certify a reproduction."""
    prepare, drive, relax = p["durations_as"]
    ns = 10**9
    if prepare == ns and relax == 2*ns and drive in (5*ns, 50*ns):
        return f"1+{drive//ns}+2 ns"
    return "short-test" if prepare+drive+relax < ns else "custom"


def analyze(folder):
    """Reject incomplete runs and align exact stage, clock and stream identities."""
    record = json.loads((folder / "run.json").read_text("utf-8"), object_pairs_hook=_unique)
    if not isinstance(record, dict) or record.get("status") != "complete":
        raise ValueError("incomplete run, inspect run.json before classification")
    p = read_protocol((folder / "film.json").read_text("utf-8"))
    disk = p["schema"] == DISK
    if record.get("sha256") != hashes(folder, disk=disk):
        raise ValueError("changed output")
    chains = trajectories(p, record.get("only"))
    if disk and (record.get("schema") != DISK or record.get("planned") != len(chains)
                 or record.get("completed") != len(chains) or record.get("timing") != timing(p)):
        raise ValueError("inconsistent disk run metadata")
    streams = manifest_csv([t for row in chains for t in row], p["study"])
    if (folder / "streams.csv").read_text("utf-8") != streams:
        raise ValueError("inconsistent stage manifest")
    result = summarize(folder, p, chains, replay=record.get("only") is not None)
    if disk and (folder / "outcomes.csv").read_text("utf-8") != result:
        raise ValueError("outcome table disagrees with endpoints")
    return result


def summarize(folder, p, chains, *, replay):
    """Reconstruct all per-trajectory labels from independently checked rows."""
    with (folder / "endpoints.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != [*identifiers(p, chains[0][0]), *OBSERVATIONS]:
            raise ValueError("unexpected endpoint schema")
        rows = list(reader)
    if len(rows) != 3*len(chains):
        raise ValueError("missing or extra stage endpoint")
    summary = []
    for i, chain in enumerate(chains):
        s = dict(study=p["study"], condition=chain[0].condition, repeat=chain[0].repeat)
        magnet = []
        for t in chain:
            row = rows[3*i+t.stage]
            ids = identifiers(p, t)
            if None in row or None in row.values() or any(row[k] != str(v) for k,v in ids.items()):
                raise ValueError("stage identity, time or current mismatch")
            region, film, err = (float(row[k]) for k in OBSERVATIONS)
            if not (0 <= err <= 2e-6 and abs(region) <= 1+2e-6 and abs(film) <= 1+2e-6):
                raise ValueError("invalid endpoint")
            s[f"{STAGES[t.stage]}_mz_region"] = region
            magnet.append(film)
        if p["schema"] == DISK:
            s.update(prepare_mz_disk=magnet[0], drive_mz_disk=magnet[1],
                     final_mz_disk=magnet[2],
                     withdrawal_as=sum(p["durations_as"][:2]), final_as=sum(p["durations_as"]),
                     timing=timing(p), replay=replay,
                     **classify(magnet[1], magnet[2]))
        else:
            s["final_mz_film"] = film
        summary.append(s)
    return rows_csv(summary)
