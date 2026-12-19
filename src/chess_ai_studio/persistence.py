"""SQLite metadata and immutable, atomically published artifact files."""

import csv
import json
import logging
import os
import sqlite3
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from filelock import FileLock, Timeout

from .config import Settings

type Row = dict[str, Any]
MIGRATIONS = (
    """
    CREATE TABLE settings(id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
    CREATE TABLE checkpoints(
        id TEXT PRIMARY KEY, run TEXT NOT NULL, parent TEXT,
        games INTEGER NOT NULL, step INTEGER NOT NULL, created REAL NOT NULL,
        pinned INTEGER NOT NULL, champion INTEGER NOT NULL DEFAULT 0, config TEXT NOT NULL,
        UNIQUE(run,games));
    CREATE UNIQUE INDEX champion_per_run ON checkpoints(run) WHERE champion=1;
    CREATE TABLE metrics(run TEXT, games INTEGER, step INTEGER, policy REAL, value REAL,
        speed REAL, seconds REAL, positions INTEGER, created REAL, checkpoint TEXT,
        PRIMARY KEY(run,games));
    CREATE TABLE replay(run TEXT, seq INTEGER, shard TEXT UNIQUE, positions INTEGER,
        PRIMARY KEY(run,seq));
    CREATE TABLE games(id TEXT PRIMARY KEY, run TEXT, source TEXT NOT NULL, checkpoint TEXT,
        job TEXT, ordinal INTEGER, opponent TEXT, color TEXT, result TEXT, score REAL,
        plies INTEGER, reason TEXT, created REAL, UNIQUE(job,source,ordinal));
    CREATE INDEX games_by_run ON games(run,source,created);
    """,
    """
    CREATE TABLE jobs(id TEXT PRIMARY KEY, checkpoint TEXT NOT NULL REFERENCES checkpoints(id),
        kind TEXT NOT NULL, status TEXT NOT NULL, request TEXT NOT NULL, protocol TEXT,
        spec TEXT, error TEXT, created REAL, finished REAL);
    CREATE UNIQUE INDEX scheduled ON jobs(checkpoint) WHERE kind='scheduled';
    CREATE TABLE ratings(job TEXT PRIMARY KEY REFERENCES jobs(id), run TEXT, checkpoint TEXT,
        games INTEGER, protocol TEXT, created REAL, wins INTEGER, draws INTEGER, losses INTEGER,
        score REAL, elo REAL, low REAL, high REAL, delta REAL, details TEXT);
    """,
)


def uid() -> str:
    return uuid4().hex


@contextmanager
def atomic(path: Path) -> Generator[BinaryIO]:
    tmp = path.with_suffix("." + uid() + ".tmp")
    try:
        with tmp.open("xb") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": record.created,
                "level": record.levelname,
                "module": record.name,
                "message": record.getMessage(),
                "exception": self.formatException(record.exc_info) if record.exc_info else None,
            }
        )


def configure_logging(root: Path, level: str) -> None:
    handler = RotatingFileHandler(
        root / "logs" / f"studio-{os.getpid()}.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        for folder in ("replay", "models", "games", "exports", "logs"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        self.path = self.root / "studio.sqlite3"
        self.migrate()
        try:
            with FileLock(str(self.root / "evaluation.lock"), timeout=0):
                self.execute(
                    "UPDATE jobs SET status='pending',error='Evaluation interrupted. Retry to resume.' WHERE status='running'"
                )
        except Timeout:
            # A different process still owns the benchmark.
            pass

    @contextmanager
    def connect(self, write: bool = False) -> Generator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def migrate(self) -> None:
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise ValueError("Database is newer than this application")
            for n, script in enumerate(MIGRATIONS[version:], version + 1):
                for statement in script.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA user_version={n}")

    def rows(self, sql: str, values: Sequence[Any] = ()) -> list[Row]:
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, values)]

    def execute(self, sql: str, values: Sequence[Any] = ()) -> None:
        with self.connect(True) as db:
            db.execute(sql, values)

    def settings(self) -> Settings:
        rows = self.rows("SELECT body FROM settings")
        if not rows:
            return Settings()
        values = json.loads(rows[0]["body"])
        # A saved v1 benchmark must keep the original move selection on resume.
        values.setdefault("benchmark", {}).setdefault("mate_guard", False)
        return Settings.model_validate(values)

    def save_settings(self, settings: Settings) -> None:
        self.execute("INSERT OR REPLACE INTO settings VALUES(1,?)", (settings.model_dump_json(),))

    def checkpoint(self, identifier: str) -> Row:
        if identifier in ("latest", "best"):
            condition = "WHERE champion=1" if identifier == "best" else ""
            rows = self.rows(f"SELECT * FROM checkpoints {condition} ORDER BY created DESC LIMIT 1")
        else:
            rows = self.rows("SELECT * FROM checkpoints WHERE id=?", (identifier,))
        if not rows:
            raise ValueError("Checkpoint unavailable. Train a model first.")
        return rows[0]

    def save_pgn(self, text: str) -> str:
        key = uid()
        with atomic(self.root / "games" / f"{key}.pgn") as file:
            file.write(text.encode())
        return key

    def game_text(self, key: str) -> str:
        if not self.rows("SELECT 1 FROM games WHERE id=?", (key,)):
            raise ValueError("Unknown game")
        return (self.root / "games" / f"{key}.pgn").read_text(encoding="utf-8")

    def enqueue(
        self, checkpoint: str, kind: str, request: Row, db: sqlite3.Connection | None = None
    ) -> str:
        if db is None:
            with self.connect(True) as tx:
                return self.enqueue(checkpoint, kind, request, tx)
        key = uid()
        db.execute("UPDATE checkpoints SET pinned=1 WHERE id=?", (checkpoint,))
        if request.get("opponent"):
            db.execute("UPDATE checkpoints SET pinned=1 WHERE id=?", (request["opponent"],))
        elif request.get("champion", True):
            incumbent = db.execute(
                "SELECT id FROM checkpoints WHERE champion=1 AND run=(SELECT run FROM checkpoints WHERE id=?)",
                (checkpoint,),
            ).fetchone()
            if incumbent:
                request = request | {"champion_id": incumbent[0]}
        db.execute(
            "INSERT INTO jobs(id,checkpoint,kind,status,request,created) VALUES(?,?,?,'pending',?,?)",
            (key, checkpoint, kind, json.dumps(request), time.time()),
        )
        return key

    def export(self, table: str, path: Path) -> int:
        if table not in {"ratings", "games", "metrics"}:
            raise ValueError("Invalid export")
        with self.connect() as db, path.open("w", encoding="utf-8-sig", newline="") as file:
            cursor = db.execute(f"SELECT * FROM {table} ORDER BY created")
            writer = csv.writer(file)
            writer.writerow([d[0] for d in cursor.description])
            count = 0
            for row in cursor:
                writer.writerow(row)
                count += 1
        return count
