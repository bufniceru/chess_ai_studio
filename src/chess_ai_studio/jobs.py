"""Foreground CLI service and isolated desktop worker lifecycle."""

import logging
import multiprocessing as mp
import queue
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch

from .config import TrainConfig
from .evaluation import Stockfish, Tournament
from .persistence import Row, Store, configure_logging
from .training import Check, Emit, Trainer, proceed, quiet


class Cancelled(Exception):
    """The last committed checkpoint remains resumable."""


class Runner:
    def __init__(self, store: Store, check: Check = proceed, emit: Emit = quiet):
        self.store, self.check, self.emit = store, check, emit

    def benchmark(self, job: str) -> None:
        engine = self.store.settings().engine
        try:
            self.emit("benchmark", {"job": job})
            if not engine:
                raise ValueError("No Stockfish path configured")
            result = Tournament(self.store, job, self.check, self.emit).run(engine)
            self.emit("measured", result)
        except Cancelled:
            raise
        except Exception as exc:
            self.store.execute(
                "UPDATE jobs SET status='pending',error=? WHERE id=?", (str(exc), job)
            )
            self.emit("warning", {"message": f"Benchmark saved for retry. {exc}"})

    def execute(self, kind: str, args: Row) -> Row:
        settings = self.store.settings()
        torch.set_num_threads(settings.threads)
        if kind == "train":
            c = TrainConfig.model_validate(args["config"])
            trainer = Trainer(
                self.store,
                c,
                resume=args.get("resume"),
                branch=args.get("branch", False),
                check=self.check,
                emit=self.emit,
                on_benchmark=self.benchmark,
            )
            self.emit("plan", {"start": trainer.games, "count": c.games, "run": trainer.run_id})
            return {"checkpoint": trainer.run(), "games": trainer.games, "step": trainer.step}
        if kind == "probe":
            with Stockfish(settings.engine) as engine:
                return engine.info
        if kind == "evaluate":
            return Tournament(self.store, args["job"], self.check, self.emit).run(settings.engine)
        raise ValueError("Unknown job type")


def _worker(root: Path, kind: str, args: Row, out: Any, paused: Any, cancel: Any) -> None:
    store = Store(root)
    configure_logging(root, store.settings().log_level)

    def check() -> None:
        while paused.is_set() and not cancel.is_set():
            cancel.wait(0.1)
        if cancel.is_set():
            raise Cancelled("Stopped by user")

    def emit(event: str, data: Row) -> None:
        if event != "position":
            logging.info("%s %s", event, data)
        out.put((event, data))

    try:
        emit("finished", Runner(store, check, emit).execute(kind, args))
    except Cancelled:
        emit("stopped", {})
    except BaseException as exc:
        logging.exception("Worker failed")
        emit("failed", {"message": str(exc) or type(exc).__name__})


class Jobs:
    """The caller serializes access. No blocking joins during normal polling."""

    def __init__(self, store: Store):
        self.store = store
        self.ctx = mp.get_context("spawn")
        self.process: Any = None
        self.out: Any = None
        self.cancel = self.ctx.Event()
        self.paused = self.ctx.Event()
        self.status = "idle"
        self.kind = ""
        self.latest: Row = {}
        self.events: deque[Row] = deque(maxlen=80)

    def start(self, kind: str, args: Row) -> None:
        self.poll()
        if self.process is not None:
            raise ValueError("A job is already active")
        self.cancel.clear()
        self.paused.clear()
        self.out = self.ctx.Queue()
        self.process = self.ctx.Process(
            target=_worker, args=(self.store.root, kind, args, self.out, self.paused, self.cancel)
        )
        self.process.start()
        self.kind = kind
        self.latest = {}
        self.status = "running"
        self.events.append(dict(event=kind, time=time.time(), data={"message": "Started"}))

    def control(self, action: str) -> None:
        if self.process is None:
            raise ValueError("No active job")
        if action == "pause" and self.status == "running":
            self.paused.set()
            self.status = "paused"
        elif action == "resume" and self.status == "paused":
            self.paused.clear()
            self.status = "running"
        elif action == "stop":
            self.cancel.set()
            self.paused.clear()
            self.status = "stopping"
        else:
            raise ValueError("Invalid job state")

    def poll(self) -> Row:
        if self.process is not None:
            finished = not self.process.is_alive()
            while True:
                try:
                    event, data = self.out.get_nowait()
                except queue.Empty:
                    break
                self.latest[event] = data
                self.events.append(dict(event=event, time=time.time(), data=data))
                if event in ("finished", "stopped", "failed"):
                    self.status = event
            if finished:
                self.process.join()
                if self.status not in ("finished", "stopped", "failed"):
                    self.status = "failed"
                    self.latest["failed"] = {
                        "message": f"Worker exited with code {self.process.exitcode}"
                    }
                self.process.close()
                self.process = None
                self.out.close()
        return dict(
            status=self.status,
            kind=self.kind,
            events=list(self.events),
            latest=self.latest,
            active=self.process is not None,
        )

    def close(self) -> None:
        if self.process is not None:
            self.control("stop")
            deadline = time.monotonic() + 15
            while self.process is not None and time.monotonic() < deadline:
                self.poll()
                time.sleep(0.05)
            if self.process is not None:
                import psutil

                try:
                    for child in psutil.Process(self.process.pid).children(recursive=True):
                        child.kill()
                except psutil.NoSuchProcess:
                    pass
                self.process.terminate()
                self.process.join(3)
                self.process.close()
                self.process = None
