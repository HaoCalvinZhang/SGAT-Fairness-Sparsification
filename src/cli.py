#!/usr/bin/env python3
"""Run FairSparsePart or open the interactive FairGNN reference lab."""

import argparse
import json
from pathlib import Path

from src.config import PARTITION, SPARSE, arguments, resolve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("run", "compare", "resume"):
        p = arguments(sub.add_parser(cmd, argument_default=argparse.SUPPRESS))
        if cmd == "compare":
            p.add_argument("--methods", nargs="+")
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--out",
        help="parent for new runs (default: FAIRSPARSEPART_SCRATCH/runs)",
    )
    p = sub.add_parser(
        "catalog", help="list registered runs or index existing run directories"
    )
    p.add_argument("--index", nargs="+", type=Path, metavar="RUN_OR_PARENT")
    p.add_argument(
        "--stage-datasets",
        action="store_true",
        help="backfill verified dataset caches when indexing older runs",
    )
    p.add_argument("--limit", type=int, default=100)
    p = sub.add_parser("replay")
    p.add_argument("source")
    p.add_argument("--out", required=True)
    p = sub.add_parser(
        "evaluate", help="verify a saved decision and recompute exact metrics"
    )
    p.add_argument("source", type=Path, help="completed run directory")
    p.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        help="classifier metric split (default: validation)",
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p.add_argument(
        "--out", type=Path, help="write to a new JSON file (default: stdout)"
    )
    # Import the sweep backend only when invoked; simple CLI help does not need torch.
    p = sub.add_parser(
        "sweep",
        help="paired pilot with validation selection and locked test evaluation",
        add_help=False,
    )
    import sys

    cli = sys.argv[1:] if argv is None else argv
    if cli[:1] == ["sweep"]:
        from src.pilot import arguments as sweep_arguments, pilot

        p.add_argument("-h", "--help", action="help")
        sweep_arguments(p)
        settings = parser.parse_args(cli)
        pilot(settings)
        return
    args = vars(parser.parse_args(cli))
    command = args.pop("command")
    if command == "catalog":
        from src.storage import catalog_records, register_run

        for path in args.get("index") or ():
            matches = (
                [path / "manifest.json"]
                if (path / "manifest.json").is_file()
                else sorted(path.rglob("manifest.json"))
            )
            if not matches:
                parser.error(f"no run manifests under {path}")
            for entry in matches:
                if (entry.parent / "config.json").is_file():
                    register_run(entry.parent, stage_missing=args["stage_datasets"])
        if args["limit"] < 1:
            parser.error("--limit must be positive")
        print(json.dumps(catalog_records(args["limit"]), indent=2, allow_nan=False))
    elif command == "serve":
        from src.lab import serve

        serve(**args)
    elif command == "replay":
        from src.evaluate import verify_record
        from src.lab import replay

        source = Path(args["source"])
        if Path(args["out"]).exists():
            parser.error("replay --out must name a new file")
        if source.is_dir() or (
            source.name == "events.ndjson"
            and (source.parent / "manifest.json").is_file()
        ):
            verify_record(source if source.is_dir() else source.parent)
        replay(args["source"], args["out"])
    elif command == "evaluate":
        from src.evaluate import evaluate

        output = args.pop("out")
        report = json.dumps(evaluate(**args), allow_nan=False, indent=2)
        if output is None:
            print(report)
        else:
            with output.open("x") as f:
                f.write(report + "\n")
    else:
        from src.runner import execute

        methods = args.pop("methods", None)
        if command == "resume" and not args.get("resume"):
            parser.error("resume requires --resume CHECKPOINT")
        if args.get("resume") and "config" not in args:
            saved_config = Path(args["resume"]).with_name("config.json")
            if saved_config.is_file():
                args["config"] = saved_config
        # A recorded run stores the path it used. Replay into a fresh directory
        # by default; an explicit --out still receives the runner's no-clobber check.
        if args.get("config") and (args["config"].parent / "manifest.json").is_file():
            args.setdefault("out", None)
        cfg = resolve(args)
        if command == "compare":
            methods = methods or [
                m
                for m in (SPARSE if cfg.task == "sparse" else PARTITION)
                if m not in ("frozen", "frozen_transfer")
            ]
            for method in methods:
                run = resolve(
                    {
                        **vars(cfg),
                        "method": method,
                        "out": str(Path(cfg.out) / method) if cfg.out else None,
                    }
                )
                result = execute(run)
                print(
                    json.dumps(
                        result.get("metrics", result)
                        | {"method": method, "run_dir": result.get("run_dir")}
                    )
                )
        else:
            result = execute(cfg)
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in result.items()
                        if k in ("status", "run_dir", "metrics", "selection_epoch")
                    }
                    if "run_dir" in result
                    else result,
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
