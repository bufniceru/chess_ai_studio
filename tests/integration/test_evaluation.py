import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import chess
import chess.engine
import pytest

from chess_ai_studio.config import Benchmark, Settings, TrainConfig
from chess_ai_studio.evaluation import Stockfish, Tournament
from chess_ai_studio.jobs import Cancelled, Runner
from chess_ai_studio.persistence import Store
from chess_ai_studio.training import Trainer


@pytest.fixture
def uci(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    mock.id = {"name": "Stockfish test"}
    mock.options = {
        "UCI_Elo": chess.engine.Option("UCI_Elo", "spin", 1200, 1200, 2200, None),
        "UCI_LimitStrength": chess.engine.Option(
            "UCI_LimitStrength", "check", False, None, None, None
        ),
    }
    mock.play.side_effect = lambda board, *a, **kw: chess.engine.PlayResult(
        next(iter(board.legal_moves)), None
    )
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda *a, **kw: mock)
    return mock


def test_engine_bounds_close(uci: MagicMock) -> None:
    with pytest.raises(ValueError, match="unsupported"), Stockfish(sys.executable) as sf:
        assert sf.info["range"] == [1200, 2200]
        sf.start(Benchmark(), 1500)
        uci.configure.assert_called_with({"UCI_LimitStrength": True, "UCI_Elo": 1500})
        sf.start(Benchmark(), 3000)
    uci.quit.assert_called_once()
    uci.close.assert_called_once()
    uci.options = {}
    with Stockfish(sys.executable) as sf:
        assert sf.info["range"] is None
        sf.start(Benchmark(limit="time", budget=0.05), None)
        assert sf.limit.time == 0.05


def test_benchmark_retry_isolation(store: Store, trained: str, uci: MagicMock) -> None:
    before = store.rows("SELECT * FROM replay")
    model = store.root / "models" / (trained + ".pt")
    weights = model.read_bytes()
    c = Benchmark(games=4, simulations=1, champion=False)
    job = store.enqueue(trained, "manual", c.model_dump())

    def cancel(event: str, data: dict) -> None:
        if event == "evaluation":
            raise Cancelled("test")

    with pytest.raises(Cancelled):
        Tournament(store, job, emit=cancel).run(sys.executable)
    assert len(store.rows("SELECT * FROM games WHERE job=?", (job,))) == 1
    assert not store.rows("SELECT * FROM ratings")
    uci.id["name"] = "Stockfish different"
    with pytest.raises(ValueError, match="protocol changed"):
        Tournament(store, job).run(sys.executable)
    uci.id["name"] = "Stockfish test"
    result = Tournament(store, job).run(sys.executable)
    rows = store.rows("SELECT * FROM games WHERE job=? ORDER BY ordinal", (job,))
    assert [r["color"] for r in rows] == ["white", "black"] * 2
    assert [r["opponent"] for r in rows] == ["1200", "1200", "2200", "2200"]
    assert sum(result[k] for k in ("wins", "draws", "losses")) == 4
    assert before == store.rows("SELECT * FROM replay")
    assert weights == model.read_bytes() and store.checkpoint(trained)["step"] == 1
    assert store.export("ratings", store.root / "results.csv") == 1
    with pytest.raises(ValueError, match="complete"):
        Tournament(store, job).run(sys.executable)


def test_guard_changes_benchmark_series(
    store: Store, trained: str, uci: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = Benchmark(games=2, simulations=1, champion=False).model_dump()
    legacy = {key: value for key, value in request.items() if key != "mate_guard"}
    protocols = []
    for settings in (legacy, request | {"mate_guard": False}, request):
        job = store.enqueue(trained, "manual", settings)
        contest = Tournament(store, job)
        monkeypatch.setattr(
            contest, "match", lambda *args: [{"score": 0.5, "opponent": "1200"}] * 2
        )
        contest.run(sys.executable)
        row = store.rows("SELECT spec,protocol FROM jobs WHERE id=?", (job,))[0]
        protocols.append(row["protocol"])
        spec = json.loads(row["spec"])
        if settings.get("mate_guard"):
            assert spec["version"] == 2 and spec["mate_guard"]
        else:
            assert spec["version"] == 1 and "mate_guard" not in spec
    assert protocols[0] == protocols[1] != protocols[2]


def test_timeout_pending(store: Store, trained: str, uci: MagicMock) -> None:
    uci.play.side_effect = TimeoutError("timeout")
    job = store.enqueue(trained, "manual", Benchmark(games=2).model_dump())
    with pytest.raises(TimeoutError):
        Tournament(store, job).run(sys.executable)
    uci.close.assert_called_once()
    assert store.rows("SELECT status FROM jobs")[0]["status"] == "pending"
    assert not store.rows("SELECT * FROM ratings")


def test_checkpoint_duel(store: Store, trained: str) -> None:
    job = store.enqueue(
        trained,
        "manual",
        {"opponent": store.checkpoint("best")["id"], "games": 2, "simulations": 1},
    )
    Tournament(store, job).run("")
    assert len(store.rows("SELECT * FROM games WHERE source='duel'")) == 2
    assert not store.rows("SELECT * FROM ratings")


def test_scheduled_champion_and_interrupted_job(
    store: Store, trained: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = store.enqueue(trained, "scheduled", Benchmark(games=2, simulations=1).model_dump())
    store.execute("UPDATE jobs SET status='running' WHERE id=?", (job,))
    recovered = Store(store.root)
    contest = Tournament(recovered, job)
    assert contest.job["status"] == "pending"
    initial = store.checkpoint("best")["id"]
    assert contest.champion == initial
    counts = []

    def games(source: str, count: int, *args) -> list[dict]:
        counts.append(count)
        return [
            {"score": 1 if i % 2 == 0 or i >= 100 else 0, "opponent": initial} for i in range(count)
        ]

    monkeypatch.setattr(contest, "match", games)
    result = contest.duel(initial, True)
    assert result["promoted"] and counts == [100, 200]
    assert store.checkpoint("best")["id"] == trained


def test_unrated_anchor(store: Store, trained: str, uci: MagicMock) -> None:
    uci.options = {}
    job = store.enqueue(
        trained, "manual", Benchmark(games=2, simulations=1, champion=False).model_dump()
    )
    result = Tournament(store, job).run(sys.executable)
    assert result["elo"] is None and result["high"] is None and result["low"] is None
    assert "unrated" in result["details"]["opponents"]


@pytest.mark.stockfish
def test_actual_scheduled_stockfish(store: Store) -> None:
    engine = os.getenv("STOCKFISH_PATH")
    if not engine or not Path(engine).is_file():
        pytest.skip("Set STOCKFISH_PATH to a Stockfish executable")
    store.save_settings(
        Settings(
            engine=engine, benchmark=Benchmark(games=2, budget=50, simulations=1, champion=False)
        )
    )
    Trainer(store, TrainConfig(benchmark_every=1), on_benchmark=Runner(store).benchmark).run()
    assert store.rows("SELECT status FROM jobs")[0]["status"] == "done"
    assert len(store.rows("SELECT * FROM ratings")) == 1
    assert len(store.rows("SELECT * FROM replay")) == 1
