"""Portable identity and serialization regression. No solver dependency."""
import hashlib
import json
import random
from time import perf_counter
from maglanes import Trajectory, manifest, manifest_csv, read_manifest, schedule


def stress():
    start = perf_counter()
    study = 32767
    jobs = [Trajectory(2**24 - 1 - i // 100, 65535 - i % 100 // 4, 255 - i % 4,
                       5000, (2+i%11)*5000, (5000,)) for i in range(100_000)]
    keys = {t.key(study) for t in jobs}
    if len(keys) != len(jobs) or max(keys) != (1 << 63) - 1:
        raise RuntimeError("duplicate or truncated key")
    expected = sorted(jobs, key=lambda t: t.identity)
    random.Random(42).shuffle(jobs)
    digests = {}
    for fmt, dump in (("json", manifest), ("csv", manifest_csv)):
        raw = dump(jobs, study)
        recovered_study, recovered = read_manifest(raw, fmt=fmt)
        if recovered_study != study or list(recovered) != expected or raw != dump(expected, study):
            raise RuntimeError(f"{fmt} round trip or ordering failure")
        digests[fmt] = hashlib.sha256(raw.encode()).hexdigest()
        del raw, recovered
    counts = {}
    for width in (1, 4, 8):
        active = [0] * width
        seen = set()
        for lane, offset, job in schedule(jobs, study, width):
            if offset != active[lane] or job.key(study) in seen:
                raise RuntimeError("bad assignment")
            active[lane] += job.steps
            seen.add(job.key(study))
        if seen != keys:
            raise RuntimeError("lost streams")
        counts[width] = max(active)
    return dict(n=len(jobs), distinct=len(keys), maximum=f"0x{max(keys):016x}",
                canonical_sha256=digests, rounds=counts, elapsed_s=perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(stress(), indent=2))
