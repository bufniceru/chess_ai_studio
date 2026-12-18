import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chess_ai_studio.config import TrainConfig
from chess_ai_studio.domain import Position, replay
from chess_ai_studio.jobs import Runner
from chess_ai_studio.ml import Inference, Network
from chess_ai_studio.persistence import MIGRATIONS, Store, atomic
from chess_ai_studio.training import Trainer, load_model, play, read_snapshot


def test_database_atomic_rollback_and_exports(store: Store, trained: str, tmp_path: Path) -> None:
    assert Store(store.root).rows("PRAGMA user_version")[0]["user_version"] == len(MIGRATIONS)
    with pytest.raises(RuntimeError), store.connect(True) as db:
        db.execute("DELETE FROM games")
        raise RuntimeError("simulate failure")
    row = store.rows("SELECT * FROM games")[0]
    assert len(replay(store.game_text(row["id"]))) == row["plies"] + 1
    dest = tmp_path / "games.csv"
    assert store.export("games", dest) == 1
    with dest.open(encoding="utf-8-sig") as file:
        assert list(csv.DictReader(file))[0]["id"] == row["id"]
    with pytest.raises(RuntimeError), atomic(dest) as f:
        f.write(b"partial")
        raise RuntimeError()
    assert row["id"] in dest.read_text(encoding="utf-8-sig")


def test_checkpoint_replay_deterministic_resume_and_branch(
    store: Store, trained: str, tmp_path: Path
) -> None:
    initial = store.checkpoint("best")

    def weights(key: str) -> dict[str, torch.Tensor]:
        return read_snapshot(store.root / "models" / (key + ".pt"))["weights"]

    assert any(not torch.equal(v, weights(initial["id"])[k]) for k, v in weights(trained).items())
    c = TrainConfig()
    restored = Trainer(store, c, resume=trained)
    assert restored.step == 1 and restored.games == 1
    state = Position().encode()
    assert np.array_equal(
        load_model(store, trained).predict(state)[0], Inference(restored.net).predict(state)[0]
    )
    x, p, z, mask = restored.replay.sample(40, np.random.default_rng(42), "cpu")
    assert x.shape == (40, 119, 8, 8) and not p[~mask].any()
    assert torch.allclose(p.sum(1), torch.ones(40))
    assert set(z.tolist()) <= {-1.0, 0.0, 1.0}
    second = restored.run()
    uninterrupted = Trainer(Store(tmp_path / "other"), TrainConfig(games=2))
    uninterrupted.run()
    assert all(
        torch.equal(v, uninterrupted.net.state_dict()[k]) for k, v in weights(second).items()
    )
    with pytest.raises(ValueError, match="branch"):
        Trainer(store, c, resume=trained).run()
    fork = Trainer(store, c, resume=trained, branch=True)
    assert not fork.replay.shards and fork.run_id != restored.run_id
    fork.run()
    assert store.checkpoint(second)["run"] == restored.run_id


def test_bad_version(store: Store, trained: str) -> None:
    path = store.root / "models" / (trained + ".pt")
    d = read_snapshot(path)
    torch.save(d | {"actions": 0}, path)
    with pytest.raises(ValueError, match="Incompatible"):
        load_model(store, trained)


def test_truncation_not_a_draw(store: Store) -> None:
    with pytest.raises(ValueError, match="Unfinished"):
        Trainer(store, TrainConfig(max_plies=1)).run()
    assert not store.rows("SELECT * FROM games") and not store.rows("SELECT * FROM replay")
    assert store.checkpoint("latest")["games"] == 0


@pytest.mark.parametrize("start", [999, 1999])
def test_exact_boundary_and_manual_retry_request(store: Store, start: int) -> None:
    c = TrainConfig()
    trainer = Trainer(store, c, on_benchmark=Runner(store).benchmark)
    trainer.games = start
    key = trainer.run()
    job = store.rows("SELECT * FROM jobs")[0]
    assert store.checkpoint(key)["games"] == start + 1
    assert job["checkpoint"] == key and job["status"] == "pending"
    assert json.loads(job["request"])["games"] == 100
    Trainer(store, c, resume=key).run()
    assert len(store.rows("SELECT * FROM jobs")) == 1
    assert store.checkpoint(key)["pinned"]


def test_parallel_and_bounded(store: Store) -> None:
    c = TrainConfig(games=3, workers=2, capacity=16, benchmark_every=2)
    trainer = Trainer(store, c)
    key = trainer.run()
    assert store.checkpoint(key)["games"] == 3
    assert len(store.rows("SELECT * FROM jobs")) == 1
    assert len(trainer.replay.shards) == 1 and len(list((store.root / "replay").glob("*.npz"))) == 1
    assert trainer.step == 3


def test_replay_labels_match_turn(store: Store) -> None:
    trainer = Trainer(store, TrainConfig())
    game = play(Inference(Network(16, 1)), trainer.c, 1)
    shard = trainer.replay.append(game)
    with np.load(store.root / "replay" / (shard.key + ".npz")) as f:
        assert np.all(f["value"][1:] == -f["value"][:-1])
        assert f["value"][0] == (
            0 if game.outcome.winner is None else 1 if game.outcome.winner else -1
        )
