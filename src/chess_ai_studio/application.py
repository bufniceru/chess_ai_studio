"""Validated desktop command service. Views receive data, never Python objects."""

import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import chess
import numpy as np
import psutil
import torch
from pydantic import Field

from .config import PROFILES, Benchmark, Schema, Settings, TrainConfig
from .domain import Position, pgn, replay
from .jobs import Jobs
from .persistence import Row, Store
from .search import Search
from .training import load_model


class Command(Schema):
    action: Literal[
        "init",
        "poll",
        "history",
        "train",
        "restore",
        "continue",
        "tune",
        "open_cuda",
        "pause",
        "resume",
        "stop",
        "save",
        "engine",
        "storage",
        "probe",
        "evaluate",
        "retry",
        "new",
        "move",
        "undo",
        "game",
        "export",
        "games",
    ]
    key: str = Field("", pattern=r"^(?:[0-9a-f]{32}|latest|best)?$")
    opponent: str = Field("", pattern=r"^(?:[0-9a-f]{32}|latest|best)?$")
    config: TrainConfig | None = None
    benchmark: Benchmark | None = None
    theme: Literal["dark", "light"] | None = None
    level: Literal["INFO", "DEBUG", "WARNING"] | None = None
    threads: int = Field(1, ge=1, le=32)
    color: Literal["white", "black"] = "white"
    move: str = Field("", max_length=5)
    simulations: int = Field(128, ge=1, le=5000)
    mate_guard: bool = True
    table: Literal["ratings", "metrics", "games", "game", "fen", "pgn"] = "ratings"
    offset: int = Field(0, ge=0, le=100000000)


class Play:
    def __init__(self, store: Store):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future: Future[chess.Move] | None = None
        self.stop = threading.Event()
        self.board = chess.Board()
        self.white = True
        self.key = ""
        self.simulations = 128
        self.mate_guard = True

    def _cancel(self) -> None:
        self.stop.set()
        if self.future:
            self.future.cancel()
            self.future = None

    def start(self, cmd: Command) -> None:
        row = self.store.checkpoint(cmd.key or "latest")
        self.store.execute("UPDATE checkpoints SET pinned=1 WHERE id=?", (row["id"],))
        self._cancel()
        self.board = chess.Board()
        self.white = cmd.color == "white"
        self.key = row["id"]
        self.simulations = cmd.simulations
        self.mate_guard = cmd.mate_guard
        self._search()

    def _search(self) -> None:
        if self.white == self.board.turn or Position(self.board).outcome():
            return
        self.stop = threading.Event()
        event = self.stop
        board = self.board.copy()
        key = self.key
        simulations = self.simulations
        guard = self.mate_guard

        def choose() -> chess.Move:
            def check() -> None:
                if event.is_set():
                    raise InterruptedError

            model = load_model(self.store, key)
            result = Search(model, simulations, check=check, mate_guard=guard).run(board)
            return result.choose(np.random.default_rng(0))

        self.future = self.pool.submit(choose)

    def push(self, move: str) -> None:
        if (
            not self.key
            or self.future
            or self.white != self.board.turn
            or Position(self.board).outcome()
        ):
            raise ValueError("Start a game and wait for your turn")
        m = chess.Move.from_uci(move)
        if m not in self.board.legal_moves:
            raise ValueError("Illegal move")
        self.board.push(m)
        self._search()

    def undo(self) -> None:
        self._cancel()
        if self.board.move_stack:
            self.board.pop()
        if self.board.turn != self.white and self.board.move_stack:
            self.board.pop()
        self._search()

    def text(self) -> str:
        names = ("You", self.key) if self.white else (self.key, "You")
        return pgn(self.board, *names, "Play AI")

    def snapshot(self) -> Row:
        if self.future and self.future.done():
            task = self.future
            self.future = None
            self.board.push(task.result())
        outcome = Position(self.board).outcome()
        return dict(
            fen=self.board.fen(),
            moves=self.board.root().variation_san(self.board.move_stack),
            legal=[m.uci() for m in self.board.legal_moves]
            if self.key and not outcome and not self.future
            else [],
            thinking=bool(self.future),
            white=self.white,
            key=self.key,
            last=self.board.peek().uci() if self.board.move_stack else "",
            result=outcome.result() + " · " + outcome.termination.name if outcome else "",
        )

    def close(self) -> None:
        self._cancel()
        self.pool.shutdown(cancel_futures=True)


def cuda_python() -> Path | None:
    """Find the sibling CUDA install only in the application's own source checkout."""
    project = Path(__file__).resolve().parents[2]
    env = project / ".local" / "cuda-venv"
    if (
        torch.version.cuda is not None
        or env.resolve() == Path(sys.prefix).resolve()
        or not (project / "src" / "chess_ai_studio" / "application.py").is_file()
    ):
        return None
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return python if python.is_file() and (env / "pyvenv.cfg").is_file() else None


class Studio:
    def __init__(
        self,
        store: Store,
        dialog: Callable[[str], str | None] | None = None,
        *,
        training_page: bool = False,
    ):
        self.lock = threading.RLock()
        self.store = store
        self.dialog = dialog
        self.training_page = training_page
        self.cuda_window: subprocess.Popen | None = None
        self.jobs = Jobs(store)
        self.play = Play(store)
        self._times = psutil.cpu_times()
        torch.set_num_threads(store.settings().threads)

    def _cpu(self) -> float:
        # Bridge requests can run on different threads, so keep our own baseline.
        current = psutil.cpu_times()
        previous, self._times = self._times, current
        busy = current.user + current.system - previous.user - previous.system
        elapsed = busy + current.idle - previous.idle
        return max(0.0, min(100.0, 100 * busy / elapsed)) if elapsed > 0 else 0.0

    def init(self) -> Row:
        return dict(
            settings=self.store.settings().model_dump(),
            root=str(self.store.root),
            profiles={k: c.model_dump() for k, c in PROFILES.items()},
            cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            cuda_launcher=cuda_python() is not None,
            cuda_build=torch.version.cuda,
            training_page=self.training_page,
            cores=psutil.cpu_count(),
            **self.snapshot(),
        )

    def snapshot(self) -> Row:
        rows = self.store.rows
        latest = rows("SELECT * FROM checkpoints ORDER BY created DESC LIMIT 1")
        run = latest[0]["run"] if latest else ""
        metrics = rows("SELECT * FROM metrics WHERE run=? ORDER BY games DESC LIMIT 100", (run,))
        totals = rows(
            """SELECT count(*) n,avg(plies) average,sum(score=1) wins,sum(score=0.5) draws,
                   sum(score=0) losses FROM games WHERE run=? AND source='self'""",
            (run,),
        )[0]
        return dict(
            job=self.jobs.poll(),
            play=self.play.snapshot(),
            cpu=self._cpu(),
            metrics=metrics[::-1],
            totals=totals,
            latest=latest[0] if latest else None,
            best=rows("SELECT id,games FROM checkpoints WHERE run=? AND champion=1", (run,)),
            recent=rows("SELECT * FROM games ORDER BY created DESC LIMIT 6"),
            jobs=rows(
                "SELECT id,checkpoint,kind,status,protocol,error,created FROM jobs ORDER BY created DESC LIMIT 50"
            ),
            ratings=rows("SELECT * FROM ratings WHERE run=? ORDER BY created DESC LIMIT 1", (run,)),
        )

    def history(self) -> Row:
        return dict(
            checkpoints=self.store.rows("SELECT * FROM checkpoints ORDER BY created DESC"),
            ratings=self.store.rows("SELECT * FROM ratings ORDER BY created"),
            metrics=self.store.rows("SELECT * FROM metrics ORDER BY created"),
            jobs=self.store.rows("SELECT * FROM jobs ORDER BY created DESC"),
            matches=self.store.rows("""SELECT job,source,opponent,count(*) n,sum(score=1) wins,
                    sum(score=0.5) draws,sum(score=0) losses FROM games WHERE job IS NOT NULL GROUP BY job,source,opponent"""),
        )

    def dispatch(self, cmd: Command) -> Row:
        with self.lock:
            return self._handle(cmd)

    def _handle(self, cmd: Command) -> Row:
        action = cmd.action
        if action == "init":
            return self.init()
        if action == "poll":
            return self.snapshot()
        if action == "history":
            return self.history()
        if action == "tune":
            latest = self.store.checkpoint("latest")
            saved = TrainConfig.saved(latest["config"])
            return dict(
                key=latest["id"],
                games=latest["games"],
                saved=saved.model_dump(),
                improved=saved.improved().model_dump(),
            )
        if action == "games":
            return {
                "rows": self.store.rows(
                    "SELECT * FROM games ORDER BY created DESC LIMIT 50 OFFSET ?", (cmd.offset,)
                )
            }
        if action in ("pause", "resume", "stop"):
            self.jobs.control(action)
        elif action == "new":
            self.play.start(cmd)
        elif action == "move":
            self.play.push(cmd.move)
        elif action == "undo":
            self.play.undo()
        elif action == "game":
            text = self.store.game_text(cmd.key)
            return {"text": text, "positions": replay(text)}
        elif action == "export":
            path = self.store.root / "exports"
            if cmd.table in ("fen", "pgn", "game"):
                content = {
                    "fen": self.play.board.fen,
                    "pgn": self.play.text,
                    "game": lambda: self.store.game_text(cmd.key),
                }[cmd.table]()
                stem = cmd.key if cmd.table == "game" else "play"
                path /= f"{stem}.{'fen' if cmd.table == 'fen' else 'pgn'}"
                path.write_text(content, encoding="utf-8")
            else:
                path /= cmd.table + ".csv"
                self.store.export(cmd.table, path)
            return {"path": str(path)}
        else:
            if self.jobs.poll()["active"]:
                raise ValueError("Finish or stop the active job before changing experiments.")
            self._idle(cmd)
        return self.snapshot()

    def _idle(self, cmd: Command) -> None:
        action = cmd.action
        settings = self.store.settings()
        if action == "open_cuda":
            python = cuda_python()
            if python is None:
                raise ValueError("The separate CUDA environment is unavailable.")
            if self.cuda_window and self.cuda_window.poll() is None:
                raise ValueError("The CUDA window is already opening or open. Check the taskbar.")
            # Use a new interpreter. CPU PyTorch is already imported in this window.
            self.cuda_window = subprocess.Popen(
                [
                    str(python),
                    "-I",
                    "-m",
                    "chess_ai_studio",
                    "--data-dir",
                    str(self.store.root),
                    "desktop",
                    "--training",
                ],
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        elif action in ("train", "restore", "continue"):
            key = None
            config = cmd.config or TrainConfig()
            if action != "train":
                row = self.store.checkpoint(cmd.key or "latest")
                config = TrainConfig.saved(row["config"])
                key = row["id"]
                if action == "continue" and cmd.config is not None:
                    if cmd.key != self.store.checkpoint("latest")["id"]:
                        raise ValueError("The latest checkpoint changed. Load its settings again.")
                    if any(
                        getattr(config, k) != getattr(cmd.config, k)
                        for k in ("channels", "blocks", "optimizer", "seed")
                    ):
                        raise ValueError("Checkpoint architecture, optimizer and seed must match")
                    config = cmd.config
            if config.device == "cuda" and not torch.cuda.is_available():
                if cuda_python():
                    raise ValueError(
                        "This window uses CPU PyTorch. Choose Training → Open CUDA window."
                    )
                if torch.version.cuda is None:
                    raise ValueError(
                        "This window uses CPU PyTorch. Install the CUDA environment or select CPU."
                    )
                raise ValueError(
                    "CUDA PyTorch cannot see an NVIDIA GPU. Check the driver or select CPU."
                )
            self.jobs.start(
                "train", dict(config=config.model_dump(), resume=key, branch=action == "restore")
            )
        elif action in ("engine", "storage"):
            if self.dialog and (selected := self.dialog(action)):
                path = Path(selected).resolve()
                if action == "engine":
                    if not path.name.lower().startswith("stockfish") or not path.is_file():
                        raise ValueError("Select the Stockfish binary")
                    self.store.save_settings(settings.model_copy(update={"engine": str(path)}))
                    self.jobs.start("probe", {})
                else:
                    other = Store(path)
                    self.play.close()
                    self.store = other
                    self.jobs = Jobs(other)
                    self.play = Play(other)
        elif action == "save":
            self.store.save_settings(
                Settings(
                    engine=settings.engine,
                    benchmark=cmd.benchmark or settings.benchmark,
                    theme=cmd.theme or settings.theme,
                    threads=cmd.threads,
                    log_level=cmd.level or settings.log_level,
                )
            )
            torch.set_num_threads(cmd.threads)
            logging.getLogger().setLevel(cmd.level or settings.log_level)
        elif action == "probe":
            self.jobs.start("probe", {})
        elif action in ("evaluate", "retry"):
            if action == "retry":
                job = cmd.key
                if not self.store.rows("SELECT id FROM jobs WHERE id=? AND status<>'done'", (job,)):
                    raise ValueError("No outstanding benchmark with that id")
            else:
                request = (cmd.benchmark or settings.benchmark).model_dump()
                if cmd.opponent:
                    request["opponent"] = self.store.checkpoint(cmd.opponent)["id"]
                job = self.store.enqueue(
                    self.store.checkpoint(cmd.key or "latest")["id"], "manual", request
                )
            self.jobs.start("evaluate", dict(job=job))
        else:
            raise ValueError("Invalid command")

    def close(self) -> None:
        self.jobs.close()
        self.play.close()


class Bridge:
    def __init__(self, studio: Studio):
        self._studio = studio

    def request(self, payload: Row) -> Row:
        try:
            cmd = Command.model_validate(payload)
            return {"ok": True, "data": self._studio.dispatch(cmd)}
        except Exception as exc:
            logging.exception("Request failed")
            return {"ok": False, "error": str(exc) or type(exc).__name__}
