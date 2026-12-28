"""Pure CPU experiment descriptions. All times are integer attoseconds."""
from dataclasses import dataclass, fields
from collections import Counter
import csv
import io
import json


SCHEMA = "maglanes/streams-v1"


@dataclass(frozen=True)
class Trajectory:
    # Per study, allocate stable condition IDs once. Never use the GPU row.
    condition: int
    repeat: int
    stage: int
    dt_as: int
    end_as: int
    observe_as: tuple[int, ...]
    parent: str | None = None

    @property
    def identity(self):
        return self.condition, self.repeat, self.stage

    @property
    def steps(self):
        return self.end_as // self.dt_as

    def key(self, study):
        # 15 + 24 + 16 + 8 bits. Stay within signed int64 in the backend.
        sizes = (15, 24, 16, 8)
        value = 0
        for i, width in zip((study, *self.identity), sizes):
            if type(i) is not int or not 0 <= i < 1 << width:
                raise ValueError("invalid study / condition / repeat / stage ID")
            value = (value << width) | i
        return value

    def __post_init__(self):
        self.key(0)
        if self.parent is not None and (not isinstance(self.parent, str) or not self.parent.strip()):
            raise ValueError("supply a nonempty parent ID or None")
        if not isinstance(self.observe_as, tuple):
            raise ValueError("observe_as must be an immutable tuple")
        if not all(type(t) is int and t > 0 for t in (self.dt_as,self.end_as,*self.observe_as)):
            raise ValueError("use positive integer attoseconds")
        if self.steps >= 1 << 63:
            raise ValueError("step index exceeds signed int64")
        if tuple(sorted(set(self.observe_as))) != self.observe_as:
            raise ValueError("observation times must be strictly increasing")
        if any(t > self.end_as or t % self.dt_as for t in (*self.observe_as,self.end_as)):
            raise ValueError("all events must lie on the local time grid")


def validate(tasks, study):
    tasks = tuple(tasks)
    if not tasks or len({t.key(study) for t in tasks}) != len(tasks):
        raise ValueError("empty study or repeated stream identity")
    return tasks


_FIELDS = tuple(f.name for f in fields(Trajectory))
_COLUMNS = ("schema", "study", *_FIELDS, "steps", "key")


def _records(tasks, study):
    for t in sorted(validate(tasks, study), key=lambda t: t.identity):
        yield dict(schema=SCHEMA, study=study, **{k: getattr(t, k) for k in _FIELDS},
                   steps=t.steps, key=f"0x{t.key(study):016x}")


def manifest(tasks, study):
    """Canonical JSON. Never pass the 63-bit packed key through a float."""
    return json.dumps(list(_records(tasks, study)), separators=(",", ":"))


def manifest_csv(tasks, study):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in _records(tasks, study):
        for k in ("observe_as", "parent"):
            row[k] = json.dumps(row[k], separators=(",", ":"))
        writer.writerow(row)
    return buf.getvalue()


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def _csv_records(raw):
    try:
        yield from _parse_csv(raw)
    except csv.Error as exc:
        raise ValueError("invalid manifest CSV") from exc


def _parse_csv(raw):
    reader = csv.DictReader(io.StringIO(raw, newline=""), strict=True)
    if tuple(reader.fieldnames or ()) != _COLUMNS:
        raise ValueError("invalid CSV header")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("missing or surplus CSV field")
        for k in _COLUMNS:
            if k not in ("schema", "key"):
                row[k] = json.loads(row[k])
        yield row


def read_manifest(raw, *, fmt="json"):
    """Recompute all derived values. Reject stale keys, even in a single row."""
    if fmt == "csv":
        rows = _csv_records(raw)
    elif fmt == "json":
        rows = json.loads(raw, object_pairs_hook=_unique)
        if type(rows) is not list:
            raise ValueError("expected an array")
    else:
        raise ValueError("unknown manifest format")
    study = None
    tasks = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() != set(_COLUMNS) or row["schema"] != SCHEMA:
            raise ValueError("invalid manifest schema")
        if study is None:
            study = row["study"]
        if type(row["study"]) is not int or study != row["study"]:
            raise ValueError("invalid or mixed study IDs")
        if type(row["observe_as"]) is not list:
            raise ValueError("expected an array of local event times")
        row["observe_as"] = tuple(row["observe_as"])
        task = Trajectory(**{k: row[k] for k in _FIELDS})
        if row["key"] != f"0x{task.key(study):016x}":
            raise ValueError("stream key mismatch")
        if type(row["steps"]) is not int or row["steps"] != task.steps:
            raise ValueError("step count mismatch")
        tasks.append(task)
    return study, validate(tasks, study)


def schedule(tasks, study, width):
    """Greedy list scheduling by local step count. No timestep changes."""
    tasks = validate(tasks, study)
    if type(width) is not int or width < 1:
        raise ValueError("invalid width")
    width = min(width, len(tasks))
    slots = [0] * width
    for job in sorted(tasks,key=lambda t:(-t.steps,t.identity)):
        slot = min(range(width),key=slots.__getitem__)
        yield slot, slots[slot], job
        slots[slot] += job.steps


def parent_counts(tasks):
    """Counts of explicit parent IDs by stage. Unknown provenance stays unknown."""
    return Counter((t.stage,t.parent) for t in tasks if t.parent is not None)
