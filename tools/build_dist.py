"""Offline wheel from the actual sdist. Run with python -I tools/build_dist.py DIR.

Use a clean build environment with setuptools>=78.1. For identical bytes
keep Python, setuptools and zlib versions fixed. Requires Python 3.12+.
"""
import ast
from email.parser import BytesParser
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import os
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
EPOCH = 1767225600
PATTERNS = ("pyproject.toml", "MANIFEST.in", "LICENSE", "LICENSE.mumax3-opt", "NOTICE.md", "README.md",
            "README.zh-CN.md", "CITATION.cff",
            "PULSES.md", "COMMON_FIELDS.md", "ENSEMBLES.md", "BACKEND.md",
            "tools/build_dist.py", "tools/check_gpu.py", "test_*.py", "stress_plan.py", "examples/*.json",
            "examples/*.csv", "maglanes/**/*.py", "maglanes/**/*.json")


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def collect():
    files = {}
    for pattern in PATTERNS:
        for p in ROOT.glob(pattern):
            require(p.is_file() and p.resolve().is_relative_to(ROOT), p)
            text = p.read_text(encoding="utf-8")
            files[p.relative_to(ROOT).as_posix()] = text.encode("utf-8")
    return files


def canonical(archive, dest, files):
    """Check the backend's sdist and normalize archive metadata."""
    buffer = BytesIO()
    seen = set()
    with tarfile.open(archive) as src, tarfile.open(fileobj=buffer, mode="w") as out:
        for mem in sorted(src.getmembers(), key=lambda m: m.name):
            require(mem.isfile() or mem.isdir(), mem.name)
            mem.uid = mem.gid = 0
            mem.uname = mem.gname = ""
            mem.mode = 0o755 if mem.isdir() else 0o644
            mem.mtime = EPOCH
            mem.pax_headers = {}
            if mem.isdir():
                out.addfile(mem)
                continue
            name = mem.name.split("/", 1)[1]
            content = src.extractfile(mem).read()
            if name in files:
                require(content == files[name], name)
                seen.add(name)
            else:
                require(name in {"PKG-INFO", "setup.cfg"} or name.startswith("maglanes.egg-info/"), name)
            out.addfile(mem, BytesIO(content))
    require(seen == files.keys(), set(files) - seen)
    with dest.open("xb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=EPOCH) as gz:
        gz.write(buffer.getvalue())


def verify(wheel, files):
    with zipfile.ZipFile(wheel) as z:
        require(z.testzip() is None, "corrupt wheel")
        entries = set(z.namelist())
        require(len(entries) == len(z.namelist()), "duplicate entry")
        require({p for p in entries if p.startswith("maglanes/")} ==
                {p for p in files if p.startswith("maglanes/")}, "package contents")
        for name in entries:
            data = z.read(name)
            require(not any(s in data for s in (b"Users\\", b".venv\\", b"Academic\\", b"/home/")), name)
            if name.startswith("maglanes/"):
                require(data == files[name], name)
                if name.endswith(".py"):
                    for item in ast.walk(ast.parse(data)):
                        if isinstance(item, ast.Import):
                            modules = [q.name for q in item.names]
                        elif isinstance(item, ast.ImportFrom):
                            modules = [item.module or ""]
                        else:
                            continue
                        require(all(m.split(".")[0] != "batchsolver" for m in modules), name)
            else:
                require(".dist-info/" in name, name)
        meta = BytesParser().parsebytes(z.read(next(s for s in entries if s.endswith("/METADATA"))))
        require(meta["Name"] == "maglanes", meta["Name"])
        require(meta["License-Expression"] == "MIT", "license expression")
        require(set(meta.get_all("License-File", [])) == {"LICENSE", "LICENSE.mumax3-opt", "NOTICE.md"},
                "license inventory")
        require(f'version: "{meta["Version"]}"' in files["CITATION.cff"].decode().splitlines(),
                "citation version")
        require(set(meta.get_all("Provides-Extra")) == {"analysis", "physics", "cuda"}, "extras")
        for name in (k for k in files if k.startswith("LICENSE") or k == "NOTICE.md"):
            require(name in meta.get_all("License-File"), name)
            entry = next(s for s in entries if s.endswith(".dist-info/licenses/" + name))
            require(z.read(entry) == files[name], name)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -I tools/build_dist.py NEW_DIRECTORY")
    if sys.version_info < (3, 12):
        raise SystemExit("use Python 3.12 or later for the release build only")
    from setuptools import build_meta
    os.environ["SOURCE_DATE_EPOCH"] = str(EPOCH)
    dist = Path(sys.argv[1]).resolve()
    dist.mkdir(exist_ok=False, parents=True)
    files = collect()
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as name:
        stage = Path(name)
        src = stage / "src"
        for key, content in files.items():
            dest = src / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        try:
            os.chdir(src)
            archive = build_meta.build_sdist(str(stage))
            canonical(stage / archive, dist / archive, files)
            unpack = stage / "unpack"
            with tarfile.open(dist / archive) as tar:
                tar.extractall(unpack, filter="data")
            root, = unpack.iterdir()
            os.chdir(root)
            wheel = build_meta.build_wheel(str(dist))
            verify(dist / wheel, files)
        finally:
            os.chdir(original)
    receipt = "".join(hashlib.sha256((dist / n).read_bytes()).hexdigest()
                      + "  " + n + "\n" for n in (archive, wheel))
    (dist / "SHA256SUMS").write_text(receipt, encoding="ascii", newline="\n")
    print(receipt, end="")


if __name__ == "__main__":
    main()
