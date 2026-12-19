"""Held-out matches. No training records or optimizer calls are available here."""

import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, Self

import chess
import chess.engine
import numpy as np
import torch
from filelock import FileLock

from .config import Benchmark
from .domain import Position, pgn, reward
from .persistence import Row, Store
from .ratings import promote, summary
from .search import Search
from .training import Check, Emit, load_model, proceed, quiet


class Opponent(Protocol):
    def move(self, board: chess.Board) -> chess.Move: ...


class Stockfish:
    def __init__(self, path: str, check: Check = proceed):
        self.check = check
        self._calls = ThreadPoolExecutor(max_workers=1)
        self.path = Path(path).expanduser().resolve()
        self.engine: chess.engine.SimpleEngine | None = None
        self.limit = chess.engine.Limit(nodes=10000)
        self.game: object = object()
        self.info: Row = {}

    def __enter__(self) -> Self:
        if not self.path.is_file() or (os.name == "nt" and self.path.suffix.lower() != ".exe"):
            raise ValueError("Choose an installed Stockfish executable in Evaluation")
        options: Row = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(str(self.path), timeout=10, **options)
            if "stockfish" not in self.engine.id.get("name", "").lower():
                raise ValueError("Expected a Stockfish UCI executable")
            opts = self.engine.options
            elo = opts.get("UCI_Elo")
            supported = (
                "UCI_LimitStrength" in opts and elo and elo.min is not None and elo.max is not None
            )
            with self.path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            self.info = {
                "name": self.engine.id["name"],
                "sha256": digest,
                "options": {
                    k: {"type": v.type, "min": v.min, "max": v.max, "default": v.default}
                    for k, v in opts.items()
                },
                "range": [elo.min, elo.max] if supported and elo else None,
            }
            self.engine.configure(
                {k: v for k, v in {"Threads": 1, "Hash": 16}.items() if k in opts}
            )
            return self
        except BaseException:
            self.close()
            raise

    def start(self, c: Benchmark, level: int | None) -> None:
        assert self.engine
        self.game = object()
        if level is not None:
            bounds = self.info["range"]
            if not bounds or not bounds[0] <= level <= bounds[1]:
                raise ValueError("Strength is unsupported by this build")
            self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": level})
        elif "UCI_LimitStrength" in self.engine.options:
            self.engine.configure({"UCI_LimitStrength": False})
        if "Clear Hash" in self.engine.options:
            self.engine.configure({"Clear Hash": None})
        if c.limit == "time":
            self.limit = chess.engine.Limit(time=c.budget)
        elif c.limit == "depth":
            self.limit = chess.engine.Limit(depth=int(c.budget))
        else:
            self.limit = chess.engine.Limit(nodes=int(c.budget))

    def move(self, board: chess.Board) -> chess.Move:
        assert self.engine
        # python-chess does not time out depth-only or node-only searches.
        future = self._calls.submit(self.engine.play, board, self.limit, game=self.game)
        deadline = time.monotonic() + (self.limit.time or 0) + 30
        while not future.done():
            try:
                future.result(timeout=0.1)
            except TimeoutError:
                if time.monotonic() > deadline:
                    self.engine.close()
                    self.engine = None
                    raise TimeoutError("Stockfish exceeded the per-move watchdog") from None
                self.check()
        result = future.result()
        if result.move is None or result.move not in board.legal_moves:
            raise ValueError("UCI engine returned an invalid move")
        return result.move

    def close(self) -> None:
        self._calls.shutdown(wait=False, cancel_futures=True)
        if self.engine:
            try:
                self.engine.quit()
            except TimeoutError, chess.engine.EngineError, OSError:
                logging.warning("Forcing UCI engine shutdown")
            finally:
                self.engine.close()
                self.engine = None

    def __exit__(self, *args: object) -> None:
        self.close()


def levels(config: Benchmark, bounds: list[int] | None) -> list[int | None]:
    if config.levels:
        if not bounds or any(not bounds[0] <= n <= bounds[1] for n in config.levels):
            raise ValueError(f"Requested Elo outside supported range {bounds}")
        return list(config.levels)
    if not bounds:
        return [None]
    count = min(5, config.games // 2, bounds[1] - bounds[0] + 1)
    return [int(x) for x in np.linspace(bounds[0], bounds[1], count).round()]


def opening(seed: int, pair: int) -> chess.Board:
    # Fixed independent seeds, sorted UCI moves and paired colors. Evaluation only.
    rng = random.Random(f"suite-v1/{seed}/{pair}")
    while True:
        board = chess.Board()
        for _ in range(6):
            moves = sorted(board.legal_moves, key=chess.Move.uci)
            if not moves:
                break
            board.push(rng.choice(moves))
        if not Position(board).outcome():
            return board


class Agent:
    def __init__(self, store: Store, key: str, c: Benchmark, check: Check):
        self.search = Search(
            load_model(store, key), c.simulations, check=check, mate_guard=c.mate_guard
        )
        self.rng = np.random.default_rng(c.seed)

    def move(self, board: chess.Board) -> chess.Move:
        return self.search.run(board).choose(self.rng)


class RandomAgent:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def move(self, board: chess.Board) -> chess.Move:
        return self.rng.choice(list(board.legal_moves))


class Tournament:
    def __init__(self, store: Store, key: str, check: Check = proceed, emit: Emit = quiet):
        self.store, self.key, self.check, self.emit = store, key, check, emit
        jobs = store.rows("SELECT * FROM jobs WHERE id=?", (key,))
        if not jobs:
            raise ValueError("Unknown evaluation job")
        self.job = jobs[0]
        self.row = store.checkpoint(self.job["checkpoint"])
        request = json.loads(self.job["request"])
        request.setdefault("mate_guard", False)
        self.opponent = request.pop("opponent", None)
        self.champion = request.pop("champion_id", None)
        self.c = Benchmark.model_validate(request)
        self.candidate = Agent(store, self.row["id"], self.c, check)

    def match(
        self,
        source: str,
        count: int,
        get_opponent: Callable[[int], tuple[Opponent, str]],
        seed: int,
    ) -> list[Row]:
        query = "SELECT * FROM games WHERE job=? AND source=? ORDER BY ordinal"
        rows = self.store.rows(query, (self.key, source))
        for i in range(len(rows), count):
            self.check()
            other, label = get_opponent(i)
            white = i % 2 == 0
            board = opening(seed, i // 2)
            agents = (other, self.candidate) if white else (self.candidate, other)
            while not (outcome := Position(board).outcome()):
                self.check()
                board.push(agents[int(board.turn)].move(board))
            score = (reward(outcome, white) + 1) / 2
            names = [self.row["id"], label]
            if not white:
                names.reverse()
            gid = self.store.save_pgn(pgn(board, names[0], names[1], source))
            self.store.execute(
                "INSERT INTO games VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    gid,
                    self.row["run"],
                    source,
                    self.row["id"],
                    self.key,
                    i,
                    label,
                    "white" if white else "black",
                    outcome.result(),
                    score,
                    board.ply(),
                    outcome.termination.name,
                    time.time(),
                ),
            )
            self.emit(
                "evaluation",
                {
                    "job": self.key,
                    "source": source,
                    "completed": i + 1,
                    "total": count,
                    "score": score,
                },
            )
        return self.store.rows(query, (self.key, source))

    def duel(self, opponent: str, official: bool) -> Row:
        rival = Agent(self.store, opponent, self.c, self.check)

        def pair(i: int) -> tuple[Opponent, str]:
            return rival, opponent

        planned = self.c.games
        if official:
            extended = self.store.rows(
                "SELECT 1 FROM games WHERE job=? AND source='duel' AND ordinal>=100 LIMIT 1",
                (self.key,),
            )
            planned = 200 if extended else 100
        rows = self.match("duel", planned, pair, self.c.seed + 1)
        result = summary(rows, False)
        if (
            official
            and len(rows) == 100
            and not promote(result["score"], 50)
            and result["score"] >= 0.5
        ):
            rows = self.match("duel", 200, pair, self.c.seed + 1)
            result = summary(rows, False)
        if official and promote(result["score"], len(rows) // 2):
            with self.store.connect(True) as db:
                if db.execute(
                    "UPDATE checkpoints SET champion=0 WHERE id=? AND champion=1", (opponent,)
                ).rowcount:
                    db.execute(
                        "UPDATE checkpoints SET champion=1,pinned=1 WHERE id=?", (self.row["id"],)
                    )
                    result["promoted"] = True
        return result

    def _anchor(self, engine: Stockfish) -> tuple[Row, str]:
        c = self.c
        pool = levels(c, engine.info["range"])
        spec = {
            "version": 1,
            "engine": engine.info,
            "pool": pool,
            "games": c.games,
            "seed": c.seed,
            "budget": c.budget,
            "limit": c.limit,
            "simulations": c.simulations,
            "suite": "six-ply-v1",
            "threads": 1,
            "hash": 16,
            "hardware": [platform.platform(), platform.processor(), os.cpu_count()],
            "torch": str(torch.__version__),
        }
        if c.mate_guard:
            spec.update(version=2, mate_guard=True)
        encoded = json.dumps(spec, sort_keys=True)
        protocol = hashlib.sha256(encoded.encode()).hexdigest()[:16]
        if self.job["protocol"] and self.job["protocol"] != protocol:
            raise ValueError(
                "Benchmark protocol changed. Restore the original engine and settings."
            )
        if self.job["kind"] == "scheduled":
            old = self.store.rows(
                "SELECT j.protocol FROM jobs j JOIN checkpoints p ON p.id=j.checkpoint WHERE p.run=? AND j.kind='scheduled' AND j.protocol IS NOT NULL LIMIT 1",
                (self.row["run"],),
            )
            if old and old[0]["protocol"] != protocol:
                raise ValueError(
                    "Scheduled anchor changed. Restore the anchor or branch for a new protocol."
                )
        self.store.execute(
            "UPDATE jobs SET protocol=?,spec=? WHERE id=?", (protocol, encoded, self.key)
        )

        def configure(i: int) -> tuple[Opponent, str]:
            level = pool[(i // 2) % len(pool)]
            engine.start(c, level)
            return engine, str(level) if level is not None else "unrated"

        rows = self.match("anchor", c.games, configure, c.seed)
        result = summary(rows, pool[0] is not None, c.k, c.glicko)
        if c.adaptive and engine.info["range"] and (result["score"] < 0.1 or result["score"] > 0.9):
            level = engine.info["range"][int(result["score"] > 0.9)]

            def extra(i: int) -> tuple[Opponent, str]:
                engine.start(c, level)
                return engine, str(level)

            self.match("adaptive", 20, extra, c.seed + 2)
        return result, protocol

    def _record(self, result: Row, protocol: str) -> None:
        prev = self.store.rows(
            "SELECT elo FROM ratings WHERE run=? AND protocol=? AND games<? ORDER BY games DESC,created DESC LIMIT 1",
            (self.row["run"], protocol, self.row["games"]),
        )
        elo = result["elo"]
        delta = (
            elo - prev[0]["elo"]
            if elo is not None and prev and prev[0]["elo"] is not None
            else None
        )
        self.store.execute(
            "INSERT OR REPLACE INTO ratings VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.key,
                self.row["run"],
                self.row["id"],
                self.row["games"],
                protocol,
                time.time(),
                result["wins"],
                result["draws"],
                result["losses"],
                result["score"],
                elo,
                result["low"],
                result["high"],
                delta,
                json.dumps(result["details"]),
            ),
        )

    def run(self, path: str) -> Row:
        with FileLock(str(self.store.root / "evaluation.lock"), timeout=0):
            if (
                self.store.rows("SELECT status FROM jobs WHERE id=?", (self.key,))[0]["status"]
                == "done"
            ):
                raise ValueError("Benchmark is already complete")
            self.store.execute(
                "UPDATE jobs SET status='running',error=NULL WHERE id=?", (self.key,)
            )
            try:
                if self.opponent:
                    result = self.duel(self.opponent, False)
                else:
                    with Stockfish(path, self.check) as engine:
                        result, protocol = self._anchor(engine)
                    if self.c.random_baseline:
                        self.match(
                            "random",
                            20,
                            lambda i: (RandomAgent(self.c.seed + i), "Random"),
                            self.c.seed + 3,
                        )
                    if self.c.champion:
                        best = (
                            self.champion
                            or self.store.rows(
                                "SELECT id FROM checkpoints WHERE run=? AND champion=1",
                                (self.row["run"],),
                            )[0]["id"]
                        )
                        if best != self.row["id"]:
                            result["details"]["duel"] = self.duel(
                                best, self.job["kind"] == "scheduled"
                            )
                    self._record(result, protocol)
                self.store.execute(
                    "UPDATE jobs SET status='done',finished=? WHERE id=?", (time.time(), self.key)
                )
                return result
            except BaseException as exc:
                self.store.execute(
                    "UPDATE jobs SET status='pending',error=? WHERE id=?", (str(exc), self.key)
                )
                raise
