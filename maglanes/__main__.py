"""Validate streams, run a rectangle or disk protocol, and check the output."""
import argparse
import csv
import json
import sys
from pathlib import Path

from .plan import manifest, manifest_csv, read_manifest, schedule
from .film import DISK, analyze, example, read_protocol, timing, trajectories


def main():
    parser = argparse.ArgumentParser(prog="maglanes")
    from . import __version__
    parser.add_argument("--version",action="version",version="%(prog)s "+__version__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    plan = commands.add_parser("plan", help="validate a JSON/CSV manifest and inspect scheduling")
    plan.add_argument("input", type=Path)
    plan.add_argument("--width", type=int, default=1)
    plan.add_argument("--film", "--protocol", action="store_true", help="plan a rectangle or disk protocol")
    plan.add_argument("--write", type=Path, help="create a normalized .json or .csv copy")
    commands.add_parser("self-check", help="check two short CPU simulations against saved endpoints")
    sample = commands.add_parser("example", help="write a packaged example")
    sample.add_argument("output", type=Path)
    kind = sample.add_mutually_exclusive_group()
    kind.add_argument("--disk", action="store_true", help="choose the 20 nm magnetic disk")
    kind.add_argument("--pulse", action="store_true", help="choose the 8 ns CUDA disk pulse")
    kind.add_argument("--ensemble", action="store_true", help="choose a short multi-clock CUDA example")
    run = commands.add_parser("run", help="run a film-v1 or disk-v1 case with the packaged solver")
    run.add_argument("input", type=Path)
    run.add_argument("output", type=Path, help="new output directory")
    run.add_argument("--width", type=int, default=1)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--update-rule", choices=("original", "stock"), default="stock",
                     help="FP32 Heun update order (default stock, original for historical runs)")
    run.add_argument("--only", type=int, nargs=2, metavar=("CONDITION", "REPEAT"),
                     help="replay one trajectory, preserving its original keys and stages")
    report = commands.add_parser("analyze", help="verify film output and print one row per trajectory")
    report.add_argument("folder", type=Path)
    pulse = commands.add_parser("pulse", help="run or resume a 20 nm CUDA disk pulse")
    pulse.add_argument("input", type=Path, help="JSON plan with integer dt_as and durations_ps")
    pulse.add_argument("folder", type=Path, help="new folder or matching checkpoint chain")
    pulse.add_argument("--pause-after", type=int, help="pause after this many additional segments")
    inspect = commands.add_parser("pulse-report", help="verify pulse checkpoints and write CSV to stdout")
    inspect.add_argument("folder", type=Path)
    batch = commands.add_parser("ensemble", help="plan or run a group of CUDA trajectories")
    batch.add_argument("input",type=Path)
    batch.add_argument("folder",type=Path,nargs="?")
    batch.add_argument("--width",type=int,default=1)
    batch.add_argument("--order",choices=("input","sorted","bucket"),default="sorted")
    batch.add_argument("--warmup",type=int,default=0,help="throwaway steps, multiple of 40")
    batch.add_argument("--eager",action="store_true",help="host launches without graph replay")
    batch.add_argument("--plan",action="store_true",help="show schedule, no torch required")
    check = commands.add_parser("ensemble-report",help="check all stage files, keys and clocks")
    check.add_argument("folder",type=Path)
    args = parser.parse_args()
    try:
        if args.cmd == "self-check":
            from .selfcheck import check
            print(json.dumps(check(), indent=2, allow_nan=False))
            return
        if args.cmd=="ensemble-report":
            from .ensemble import inspect as audit
            print(json.dumps(audit(args.folder),indent=2,allow_nan=False))
            return
        if args.cmd=="ensemble":
            if args.plan:
                from .batches import load_experiment,outline
                print(json.dumps(outline(load_experiment(args.input.read_text(encoding="utf-8-sig")),
                                         args.width,args.order),indent=2))
            else:
                if args.folder is None:
                    raise ValueError("choose a new output folder or use --plan")
                from .ensemble import execute
                receipt=execute(args.input,args.folder,args.width,order=args.order,
                                graph=not args.eager,warmup=args.warmup)
                print(json.dumps({k:receipt[k] for k in ("trajectory_steps","prepare_s","hot_s")}))
            return
        if args.cmd in ("pulse", "pulse-report"):
            from .outcomes import observations
            if args.cmd == "pulse":
                from .longpulse import simulate as advance
                from .plan import _unique
                data = json.loads(args.input.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
                finished = advance(data, args.folder, pause_after=args.pause_after,
                                   progress=lambda msg: print(msg, file=sys.stderr))
                if finished is None:
                    print("Paused at a verified checkpoint.", file=sys.stderr)
                    return
            from .film import rows_csv
            print(rows_csv(list(observations(args.folder))), end="")
            return
        if args.cmd == "example":
            from importlib.resources import files
            if args.pulse or args.ensemble:
                name = "pulse.json" if args.pulse else "ensemble.json"
                data = files("maglanes").joinpath(name).read_text(encoding="utf-8")
            else:
                data = example(disk=args.disk)
            with args.output.open("x", encoding="utf-8", newline="") as f:
                f.write(data)
            return
        if args.cmd == "analyze":
            print(analyze(args.folder), end="")
            return
        if args.width < 1:
            raise ValueError("positive width required")
        raw = args.input.read_text(encoding="utf-8-sig")
        if args.cmd == "run":
            from .simulate import simulate
            simulate(read_protocol(raw), args.output, args.device, args.width,
                     update_rule=args.update_rule, only=args.only)
            print(analyze(args.output), end="")
            return
        if args.film:
            protocol = read_protocol(raw)
            study = protocol["study"]
            chains = trajectories(protocol)
            tasks = [t for row in chains for t in row]
            rounds = ((len(chains) + args.width - 1) // args.width) * sum(t.steps for t in chains[0])
            if protocol["schema"] == DISK:
                ends = ",".join(str(sum(protocol["durations_as"][:i])) for i in range(1, 4))
                print(f"disk_timing={timing(protocol)} absolute_endpoints_as={ends}")
        else:
            study, tasks = read_manifest(raw, fmt=args.input.suffix[1:].lower())
            if len({(t.condition, t.repeat) for t in tasks}) != len(tasks):
                print("Warning: rounds assume independent ready jobs. Stage dependencies "
                      "must be enforced by the caller.", file=sys.stderr)
            rounds = max(start + task.steps for _, start, task in schedule(tasks, study, args.width))
        if args.write:
            writer = {".csv": manifest_csv, ".json": manifest}.get(args.write.suffix.lower())
            if writer is None:
                raise ValueError("choose .json or .csv for output")
            data = writer(tasks, study)
            with args.write.open("x", encoding="utf-8", newline="") as f:
                f.write(data)
    except (OSError, ValueError, csv.Error, RuntimeError, FloatingPointError, ImportError,
            KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"study={study} rows={len(tasks)} width={args.width} rounds={rounds} "
          f"trajectory_steps={sum(t.steps for t in tasks)}")


if __name__ == "__main__":
    main()
