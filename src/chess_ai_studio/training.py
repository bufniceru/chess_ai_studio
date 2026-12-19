"""Seeded self-play, disk replay, optimization and restartable training."""

import logging
import math
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np
import torch
from filelock import FileLock
from torch import Tensor

from .config import TrainConfig
from .domain import ACTIONS, ENCODING, PLANES, SIZE, Position, action, pgn, reward
from .ml import Batcher, Inference, Network, Predictor, State, losses
from .persistence import Row, Store, atomic, uid
from .search import Search

type Emit = Callable[[str, Row], None]
type Check = Callable[[], None]


def quiet(event: str, data: Row) -> None:
    logging.info("%s %s", event, data)


def proceed() -> None:
    pass


@dataclass
class Trajectory:
    board: chess.Board
    states: list[State]
    targets: list[tuple[list[int], State]]
    outcome: chess.Outcome
    tactics: list[int] = field(default_factory=list)


def training_window(
    store: Store, run: str, games: int, config: TrainConfig
) -> tuple[TrainConfig, Row]:
    """Derive a stable plan from the preceding complete block of 100 self-play games."""
    end = games // 100 * 100
    if not config.auto_tune or not end:
        return config, {}
    row = store.rows(
        """SELECT count(*) AS games, avg(plies) AS length,
                  avg(reason='THREEFOLD_REPETITION') AS repetition
           FROM games WHERE run=? AND source='self' AND ordinal>? AND ordinal<=?""",
        (run, end - 100, end),
    )[0]
    if row["games"] != 100:
        return config, {}
    # Aim for one ordinary sample per generated ply, with a bounded compute increase.
    needed = math.ceil(
        row["length"] * config.update_every / (config.batch * (1 - config.tactical_fraction))
    )
    changes = {"updates": max(config.updates, min(8, needed))}
    if row["repetition"] >= 0.5:
        changes["repetition_penalty"] = min(0.95, config.repetition_penalty + 0.15)
        changes["warm_plies"] = min(1000, config.warm_plies + 10)
    return config.model_copy(update=changes), {"through": end, **row}


def play(
    model: Predictor, c: TrainConfig, number: int, check: Check = proceed, emit: Emit = quiet
) -> Trajectory:
    rng = np.random.default_rng([c.seed, number])
    board = chess.Board()
    position = Position(board)
    states = []
    targets = []
    tactics = []
    # Both sides use this group's frozen weights. The deeper side alternates colors.
    searches = {
        side: Search(
            model,
            c.simulations * (c.partner_factor if side == bool(number % 2) else 1),
            c.cpuct,
            check,
            mate_guard=c.mate_guard,
            repetition_penalty=c.repetition_penalty,
        )
        for side in chess.COLORS
    }
    while not (outcome := position.outcome()):
        check()
        if c.max_plies and board.ply() >= c.max_plies:
            raise ValueError(
                "Move limit reached. Unfinished game excluded. Raise the limit or use zero."
            )
        result = searches[board.turn].run(board, rng, c.noise, c.alpha)
        if result.tactical:
            tactics.append(board.ply())
        states.append(position.encode())
        targets.append(([action(m, board.turn) for m in result.moves], result.policy))
        board.push(result.choose(rng, c.temperature if board.ply() < c.warm_plies else 0))
        if board.ply() % 10 == 0:
            emit("position", {"game": number, "ply": board.ply(), "fen": board.fen()})
    return Trajectory(board, states, targets, outcome, tactics)


@dataclass
class Shard:
    key: str
    length: int
    tactics: list[int] | None = None


class Replay:
    """Each index entry is a completed self-play game. Store legal support sparsely."""

    def __init__(self, store: Store, run: str, capacity: int):
        self.folder = store.root / "replay"
        self.capacity = capacity
        self.shards = [
            Shard(row["shard"], row["positions"])
            for row in store.rows("SELECT * FROM replay WHERE run=? ORDER BY seq", (run,))
        ]

    def append(self, game: Trajectory) -> Shard:
        key = uid()
        indices = np.concatenate([np.asarray(a, dtype=np.uint16) for a, _ in game.targets])
        policy = np.concatenate([p for _, p in game.targets])
        offsets = np.cumsum([0] + [len(a) for a, _ in game.targets], dtype=np.int32)
        board = np.stack(game.states)
        value = np.array(
            [reward(game.outcome, i % 2 == 0) for i in range(len(board))], dtype=np.float32
        )
        with atomic(self.folder / f"{key}.npz") as f:
            np.savez_compressed(
                f,
                bits=np.packbits(board[:, :-1].astype(np.uint8), axis=-1),
                clocks=board[:, -1, 0, 0],
                offsets=offsets,
                indices=indices,
                policy=policy,
                value=value,
                tactics=np.asarray(game.tactics, dtype=np.int32),
            )
        shard = Shard(key, len(board), game.tactics)
        self.shards.append(shard)
        return shard

    def trim(self) -> list[Shard]:
        removed = []
        n = sum(s.length for s in self.shards)
        while len(self.shards) > 1 and n - self.shards[0].length >= self.capacity:
            old = self.shards.pop(0)
            n -= old.length
            removed.append(old)
        return removed

    def exercises(self, start: int) -> list[int]:
        """Return tactical ply offsets inside the live replay window, including after resume."""
        base = 0
        indices = []
        for shard in self.shards:
            if base + shard.length > start:
                if shard.tactics is None:
                    with np.load(self.folder / f"{shard.key}.npz", allow_pickle=False) as data:
                        shard.tactics = data["tactics"].tolist() if "tactics" in data else []
                indices.extend(base + i for i in shard.tactics if base + i >= start)
            base += shard.length
        return indices

    def sample(
        self, batch: int, rng: np.random.Generator, device: str, tactical_fraction: float = 0
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ends = np.cumsum([s.length for s in self.shards])
        n = int(ends[-1])
        start = max(0, n - self.capacity)
        picks = rng.integers(start, n, size=batch)
        quota = int(batch * tactical_fraction)
        if quota:
            exercises = self.exercises(start)
            # Never fill a whole exercise quota with the same lone mate.
            count = min(quota, len(exercises))
            if count:
                picks[:count] = rng.choice(exercises, size=count, replace=False)
        groups = np.searchsorted(ends, picks, side="right")
        boards = np.empty((batch, PLANES, 8, 8), dtype=np.float32)
        policy = np.zeros((batch, SIZE), dtype=np.float32)
        mask = np.zeros((batch, SIZE), dtype=np.bool_)
        targets = np.empty(batch, dtype=np.float32)
        for group in np.unique(groups):
            shard = self.shards[int(group)]
            selection = np.flatnonzero(groups == group)
            local = picks[selection] - ends[group] + shard.length
            with np.load(self.folder / f"{shard.key}.npz", allow_pickle=False) as data:
                boards[selection, :-1] = np.unpackbits(data["bits"][local], axis=-1)
                boards[selection, -1] = data["clocks"][local, None, None]
                targets[selection] = data["value"][local]
                offsets, indices, weights = data["offsets"], data["indices"], data["policy"]
                for i, j in zip(selection, local, strict=True):
                    section = slice(offsets[j], offsets[j + 1])
                    legal = indices[section]
                    policy[i, legal] = weights[section]
                    mask[i, legal] = True
        return (
            torch.from_numpy(boards).to(device),
            torch.from_numpy(policy).to(device),
            torch.from_numpy(targets).to(device),
            torch.from_numpy(mask).to(device),
        )


def read_snapshot(path: Path) -> Row:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data.get("format"), data.get("encoding"), data.get("actions")) != (1, ENCODING, ACTIONS):
        raise ValueError("Incompatible checkpoint format, encoding or action space")
    return data


def load_model(store: Store, key: str) -> Inference:
    row = store.checkpoint(key)
    data = read_snapshot(store.root / "models" / (row["id"] + ".pt"))
    c = TrainConfig.model_validate(data["config"])
    net = Network(c.channels, c.blocks)
    net.load_state_dict(data["weights"])
    return Inference(net)


class Trainer:
    def __init__(
        self,
        store: Store,
        c: TrainConfig,
        *,
        resume: str | None = None,
        branch: bool = False,
        check: Check = proceed,
        emit: Emit = quiet,
        on_benchmark: Callable[[str], None] | None = None,
    ):
        self.store, self.c, self.check, self.emit, self.on_benchmark = (
            store,
            c,
            check,
            emit,
            on_benchmark,
        )
        if c.device == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA unavailable. Use the CUDA dependency group and a compatible driver."
            )
        torch.set_num_threads(c.threads)
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        self.rng = np.random.default_rng(c.seed)
        self.net = Network(c.channels, c.blocks).to(c.device)
        self.opt = (torch.optim.AdamW if c.optimizer == "AdamW" else torch.optim.SGD)(
            self.net.parameters(), lr=c.lr, weight_decay=c.decay
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, 10000, gamma=0.9)
        self.games = self.step = 0
        self.run_id = uid()
        self.latest = ""
        self.initial = True
        if resume:
            self._restore(resume, branch)
        self.replay = Replay(store, self.run_id, c.capacity)

    def _restore(self, key: str, branch: bool) -> None:
        row = self.store.checkpoint(key)
        self.latest = row["id"]
        data = read_snapshot(self.store.root / "models" / (self.latest + ".pt"))
        old = TrainConfig.model_validate(data["config"])
        if any(
            getattr(old, k) != getattr(self.c, k)
            for k in ("channels", "blocks", "optimizer", "seed")
        ):
            raise ValueError("Checkpoint architecture, optimizer and seed must match")
        self.net.load_state_dict(data["weights"])
        self.opt.load_state_dict(data["optimizer"])
        self.scheduler.load_state_dict(data["scheduler"])
        if old.lr != self.c.lr:
            for group in self.opt.param_groups:
                group["lr"] = self.c.lr
                group["initial_lr"] = self.c.lr
            self.scheduler.base_lrs = [self.c.lr] * len(self.opt.param_groups)
        for group in self.opt.param_groups:
            group["weight_decay"] = self.c.decay
        self.games, self.step = data["games"], data["step"]
        self.rng.bit_generator.state = data["numpy"]
        random.setstate(data["random"])
        torch.set_rng_state(data["torch"])
        if self.c.device == "cuda" and data["cuda"] is not None:
            torch.cuda.set_rng_state_all(data["cuda"])
        if not branch:
            self.run_id = row["run"]
            self.initial = False

    def update(self) -> tuple[float, float]:
        self.net.train()
        x, p, z, mask = self.replay.sample(
            self.c.batch, self.rng, self.c.device, self.c.tactical_fraction
        )
        self.opt.zero_grad(set_to_none=True)
        policy, value = losses(*self.net(x), p, z, mask)
        (policy + value).backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.c.clip, error_if_nonfinite=True)
        self.opt.step()
        self.scheduler.step()
        self.step += 1
        return float(policy.detach()), float(value.detach())

    def _write(self, key: str) -> None:
        with atomic(self.store.root / "models" / f"{key}.pt") as f:
            torch.save(
                dict(
                    format=1,
                    encoding=ENCODING,
                    actions=ACTIONS,
                    weights=self.net.state_dict(),
                    optimizer=self.opt.state_dict(),
                    scheduler=self.scheduler.state_dict(),
                    step=self.step,
                    games=self.games,
                    config=self.c.model_dump(),
                    random=random.getstate(),
                    numpy=self.rng.bit_generator.state,
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if self.c.device == "cuda" else None,
                ),
                f,
            )

    def _commit(
        self, records: list[tuple[Trajectory, Shard]], removed: list[Shard], stats: Row, pin: bool
    ) -> str | None:
        key = uid()
        self._write(key)
        due = bool(records and self.games % self.c.benchmark_every == 0)
        settings = self.store.settings()
        now = time.time()
        job = None
        with self.store.connect(True) as db:
            db.execute(
                "INSERT INTO checkpoints VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    self.run_id,
                    self.latest or None,
                    self.games,
                    self.step,
                    now,
                    int(pin or due),
                    int(self.initial),
                    self.c.model_dump_json(),
                ),
            )
            for i, (game, shard) in enumerate(records, self.games - len(records) + 1):
                db.execute(
                    "INSERT INTO replay VALUES(?,?,?,?)", (self.run_id, i, shard.key, shard.length)
                )
                gid = self.store.save_pgn(pgn(game.board, "Self", "Self", "Training"))
                db.execute(
                    "INSERT INTO games VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        gid,
                        self.run_id,
                        "self",
                        self.latest,
                        None,
                        i,
                        "Self",
                        "white",
                        game.outcome.result(),
                        (reward(game.outcome, True) + 1) / 2,
                        game.board.ply(),
                        game.outcome.termination.name,
                        now,
                    ),
                )
            db.executemany("DELETE FROM replay WHERE shard=?", [(s.key,) for s in removed])
            if records:
                db.execute(
                    "INSERT INTO metrics VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        self.run_id,
                        self.games,
                        self.step,
                        stats.get("policy"),
                        stats.get("value"),
                        stats["speed"],
                        stats["seconds"],
                        stats["positions"],
                        now,
                        key,
                    ),
                )
            if due:
                job = self.store.enqueue(key, "scheduled", settings.benchmark.model_dump(), db)
            obsolete = db.execute(
                "SELECT id FROM checkpoints WHERE run=? AND pinned=0 AND champion=0 AND id<>?",
                (self.run_id, key),
            ).fetchall()
            db.executemany("DELETE FROM checkpoints WHERE id=?", [(r[0],) for r in obsolete])
        for r in obsolete:
            (self.store.root / "models" / (r[0] + ".pt")).unlink(missing_ok=True)
        for s in removed:
            (self.store.root / "replay" / (s.key + ".npz")).unlink(missing_ok=True)
        self.latest = key
        self.initial = False
        self.emit(
            "checkpoint",
            dict(checkpoint=key, run=self.run_id, games=self.games, step=self.step, **stats),
        )
        return job

    def run(self) -> str:
        with FileLock(str(self.store.root / "train.lock"), timeout=0):
            if self.initial:
                self._commit([], [], {}, True)
            elif self.store.rows(
                "SELECT 1 FROM checkpoints WHERE run=? AND games>?", (self.run_id, self.games)
            ):
                raise ValueError("Use restore to branch from an older checkpoint")
            target = self.games + self.c.games
            window = -1
            c = self.c
            with ThreadPoolExecutor(max_workers=self.c.workers) as pool:
                while self.games < target:
                    self.check()
                    start = time.monotonic()
                    if window != self.games // 100:
                        window = self.games // 100
                        c, evidence = training_window(self.store, self.run_id, self.games, self.c)
                        self.emit(
                            "schedule",
                            dict(
                                updates=c.updates,
                                warm_plies=c.warm_plies,
                                repetition_penalty=c.repetition_penalty,
                                partner_factor=c.partner_factor,
                                evidence=evidence,
                                device=c.device,
                                workers=c.workers,
                            ),
                        )
                    count = min(
                        c.workers,
                        target - self.games,
                        100 - self.games % 100 if c.auto_tune else c.workers,
                        *[n - self.games % n for n in (c.benchmark_every, c.save_every)],
                    )
                    engine = Inference(self.net, c.device)
                    batcher = Batcher(engine, count) if count > 1 else None
                    futures = []
                    try:
                        for i in range(count):
                            future = pool.submit(
                                play,
                                batcher or engine,
                                c,
                                self.games + i + 1,
                                self.check,
                                self.emit,
                            )
                            futures.append(future)
                            if batcher:
                                future.add_done_callback(batcher.retire)
                        games = [f.result() for f in futures]
                    finally:
                        if batcher:
                            for f in futures:
                                if not f.cancelled():
                                    f.exception()
                            batcher.close()
                    stats: Row = {}
                    records = []
                    for game in games:
                        self.check()
                        shard = self.replay.append(game)
                        records.append((game, shard))
                        self.games += 1
                        if self.games % c.update_every == 0:
                            for _ in range(c.updates):
                                self.check()
                                stats["policy"], stats["value"] = self.update()
                    stats["tactics"] = sum(len(g.tactics) for g in games)
                    if batcher:
                        stats["inference_batch"] = batcher.mean_batch
                    seconds = time.monotonic() - start
                    positions = sum(s.length for _, s in records)
                    stats.update(seconds=seconds, positions=positions, speed=positions / seconds)
                    job = self._commit(
                        records,
                        self.replay.trim(),
                        stats,
                        self.games == target or self.games % c.save_every == 0,
                    )
                    if job and self.on_benchmark:
                        self.on_benchmark(job)
        return self.latest
