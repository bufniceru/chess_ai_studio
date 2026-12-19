"""Command-line entry point. Desktop dependencies load only when requested."""

import argparse
import json
import logging
import multiprocessing
import os
import platform
import sys
from pathlib import Path

import torch

from .config import PROFILES, Benchmark, TrainConfig
from .jobs import Runner
from .persistence import Row, Store, configure_logging


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chess-ai-studio")
    p.add_argument(
        "--data-dir", type=Path, default=Path(os.environ.get("CHESS_STUDIO_DATA", "data"))
    )
    modes = p.add_subparsers(dest="command")
    desktop = modes.add_parser("desktop")
    desktop.add_argument("--training", action="store_true", help="Open the Training page")
    doctor = modes.add_parser("doctor")
    doctor.add_argument("--stockfish", type=Path)
    train = modes.add_parser("train")
    train.add_argument("--profile", choices=list(PROFILES), default="smoke")
    train.add_argument(
        "--improve",
        action="store_true",
        help="Apply improved training settings to the selected profile or checkpoint",
    )
    restart = train.add_mutually_exclusive_group()
    restart.add_argument("--resume")
    restart.add_argument("--restore")
    for field, info in TrainConfig.model_fields.items():
        if info.annotation is bool:
            train.add_argument(
                "--" + field.replace("_", "-"), dest=field, action=argparse.BooleanOptionalAction
            )
        elif field != "supervised_pretraining":
            train.add_argument("--" + field.replace("_", "-"), dest=field)
    evaluation = modes.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", default="latest")
    evaluation.add_argument("--stockfish", type=Path)
    evaluation.add_argument("--against", help="Checkpoint id, best or latest")
    evaluation.add_argument("--retry", metavar="JOB")
    evaluation.add_argument("--save-protocol", action="store_true")
    evaluation.add_argument("--levels", nargs="+", type=int)
    for field in ("limit", "games", "simulations", "budget", "seed", "k"):
        evaluation.add_argument("--" + field)
    for field in ("champion", "random_baseline", "glicko", "adaptive", "mate_guard"):
        evaluation.add_argument(
            "--" + field.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None
        )
    for mode in ("ratings", "checkpoints", "jobs"):
        modes.add_parser(mode)
    export = modes.add_parser("export")
    export.add_argument("table", choices=["ratings", "metrics", "games", "pgn"])
    export.add_argument("--output", type=Path, required=True)
    return p


def report(event: str, data: Row) -> None:
    if event != "position":
        logging.info("%s %s", event, data)
        print(event, json.dumps(data), file=sys.stderr, flush=True)


def execute(args: argparse.Namespace, store: Store) -> Row | list[Row] | None:
    command = args.command
    settings = store.settings()
    runner = Runner(store, emit=report)
    if getattr(args, "stockfish", None):
        settings = settings.model_copy(update={"engine": str(args.stockfish.resolve())})
        store.save_settings(settings)
    if command == "doctor":
        info: Row = dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            cuda=torch.cuda.is_available(),
            storage=str(store.root),
            stockfish=None,
        )
        if settings.engine:
            info["stockfish"] = runner.execute("probe", {})
        return info
    if command == "train":
        resume = args.resume or args.restore
        c = (
            TrainConfig.saved(store.checkpoint(resume)["config"])
            if resume
            else PROFILES[args.profile]
        )
        edits = {
            k: v for k, v in vars(args).items() if k in TrainConfig.model_fields and v is not None
        }
        if args.improve or args.profile == "improved":
            if args.device is not None:
                c = TrainConfig.model_validate(c.model_dump() | {"device": args.device})
            c = c.improved()
        return runner.execute(
            "train", dict(config=c.model_dump() | edits, resume=resume, branch=bool(args.restore))
        )
    if command == "evaluate":
        if args.retry:
            job = args.retry
        else:
            edits = {
                k: v for k, v in vars(args).items() if k in Benchmark.model_fields and v is not None
            }
            config = Benchmark.model_validate(settings.benchmark.model_dump() | edits)
            if args.save_protocol:
                store.save_settings(settings.model_copy(update={"benchmark": config}))
            req = config.model_dump()
            if args.against:
                req["opponent"] = store.checkpoint(args.against)["id"]
            job = store.enqueue(store.checkpoint(args.checkpoint)["id"], "manual", req)
        return runner.execute("evaluate", dict(job=job))
    if command in ("checkpoints", "ratings", "jobs"):
        return store.rows(f"SELECT * FROM {command} ORDER BY created DESC")
    if command == "export":
        path = args.output
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.table == "pgn":
            rows = store.rows("SELECT id FROM games ORDER BY created")
            with path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(store.game_text(row["id"]) + "\n\n")
            count = len(rows)
        else:
            count = store.export(args.table, path)
        return {"rows": count, "output": str(path)}
    from .desktop import launch

    launch(store, training_page=getattr(args, "training", False))
    return None


def main() -> int:
    multiprocessing.freeze_support()
    args = parser().parse_args()
    try:
        store = Store(args.data_dir)
        configure_logging(store.root, store.settings().log_level)
        result = execute(args, store)
        if result is not None:
            print(json.dumps(result, indent=2))
    except KeyboardInterrupt:
        print("Interrupted. Resume from the last committed checkpoint.", file=sys.stderr)
        return 130
    except Exception as exc:
        logging.exception("Command failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
