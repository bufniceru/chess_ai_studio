"""Search safety, tactical targets, repetition, and measured training adjustments."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import chess
import numpy as np
import pytest
import torch
from pydantic import ValidationError

from chess_ai_studio.__main__ import parser
from chess_ai_studio.application import Command, Studio
from chess_ai_studio.config import PROFILES, Benchmark, TrainConfig
from chess_ai_studio.domain import SIZE, Position, action
from chess_ai_studio.ml import Batcher, Inference, Network, State
from chess_ai_studio.persistence import Store
from chess_ai_studio.search import Node, Search, SearchResult, mating_moves, prepare_root
from chess_ai_studio.training import Replay, Trajectory, play, training_window


class Biased:
    def __init__(self, move: str, side: bool = True):
        self.index = action(chess.Move.from_uci(move), side)

    def predict(self, state: State) -> tuple[State, float]:
        logits = np.zeros(SIZE, dtype=np.float32)
        logits[self.index] = 1000  # also tests zero remaining prior after pruning
        return logits, 0.0


def test_guard_keeps_mask_and_rejects_mate_in_one_even_with_noise() -> None:
    board = chess.Board()
    board.push_san("f3")
    board.push_san("e5")
    before = board.fen(), board.move_stack.copy()
    blunder = chess.Move.from_uci("g2g4")
    model = Biased("g2g4")
    unsafe = Search(model, 1, mate_guard=False).run(board)
    rng = np.random.default_rng(42)
    assert unsafe.choose(rng) == blunder
    for noise in (0, 0.25, 1):
        result = Search(model, 2).run(board, rng, noise)
        assert set(result.moves) == set(board.legal_moves)
        assert result.tactical and result.policy[result.moves.index(blunder)] == 0
        assert result.policy.sum() == pytest.approx(1)
        for move, p in zip(result.moves, result.policy, strict=True):
            if p:
                board.push(move)
                assert not mating_moves(board)
                board.pop()
    assert before == (board.fen(), board.move_stack)
    board.push(blunder)
    mate = Search(Biased("a7a5", False), 1).run(board)
    assert mate.tactical
    assert mate.choose(rng, 1).uci() == "d8h4"
    assert mate.value == 1


def test_guard_all_losing_and_claimable_draw() -> None:
    # Limit the candidate set to one losing move to exercise the all-unsafe fallback.
    b = chess.Board()
    b.push_san("f3")
    b.push_san("e5")
    g4 = chess.Move.from_uci("g2g4")
    root = Node(children={g4: Node()})
    assert not prepare_root(b, root, True, 0)
    assert list(root.children) == [g4]
    # Na3 permits ...Qh4#, but first Black can claim a draw by intended move.
    draw = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 98 3")
    knight = chess.Move.from_uci("b1a3")
    assert Position(draw).outcome() is None
    draw.push(knight)
    assert mating_moves(draw) and Position(draw).outcome() == chess.Outcome(
        chess.Termination.FIFTY_MOVES, None
    )
    draw.pop()
    root = Node(children={knight: Node(), chess.Move.from_uci("e2e4"): Node()})
    prepare_root(draw, root, True, 0)
    assert knight in root.children
    draw.halfmove_clock = 0
    prepare_root(draw, root, True, 0)
    assert knight not in root.children


def test_repetition_prior_preserves_rules_and_board() -> None:
    board = chess.Board()
    for move in ("Nf3", "Nf6", "Ng1"):
        board.push_san(move)
    back = chess.Move.from_uci("f6g8")
    fresh = chess.Move.from_uci("f6e4")
    root = Node(children={back: Node(0.5), fresh: Node(0.5)})
    assert not prepare_root(board, root, False, 0.75)
    assert root.children[back].prior == pytest.approx(0.2)
    assert root.children[fresh].prior == pytest.approx(0.8)
    assert board.ply() == 3
    for san in ("Ng8", "Nf3", "Nf6", "Ng1"):
        board.push_san(san)
    assert Position(board).outcome() == chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    assert not Search(Biased("f6g8", False), 1, repetition_penalty=0.9).run(board).moves


def test_deeper_partner_alternates_and_collects_exercises(monkeypatch: pytest.MonkeyPatch) -> None:
    budgets = []

    def scripted(self: Search, board: chess.Board, *args) -> SearchResult:
        budgets.append(self.simulations)
        move = board.parse_san(("f3", "e5", "g4", "Qh4#")[board.ply()])
        return SearchResult([move], np.ones(1, dtype=np.float32), 0, board.ply() == 3)

    monkeypatch.setattr(Search, "run", scripted)
    config = TrainConfig(partner_factor=3)
    for i in [1, 2]:
        g = play(Biased("g2g4"), config, i)
        assert g.tactics == [3]
    assert budgets == [6, 2, 6, 2, 2, 6, 2, 6]


def test_tactical_replay_window_and_legacy_shards(store: Store) -> None:
    # Distinct halfmove clocks make the selected positions observable.
    replay = Replay(store, "r", 16)
    states = []
    for i in range(24):
        state = Position().encode()
        state[-1].fill(i)
        states.append(state)
    game = Trajectory(
        chess.Board(),
        states,
        [([0], np.ones(1, dtype=np.float32))] * 24,
        chess.Outcome(chess.Termination.CHECKMATE, True),
        [2, 12, 16, 19, 21],
    )
    shard = replay.append(game)
    store.execute("INSERT INTO replay VALUES(?,?,?,?)", ("r", 1, shard.key, shard.length))
    replay = Replay(store, "r", 16)
    assert replay.exercises(8) == [12, 16, 19, 21]
    x, p, z, mask = replay.sample(8, np.random.default_rng(17), "cpu", 0.5)
    assert set(x[:4, -1, 0, 0].tolist()) == {12, 16, 19, 21}
    assert x[:, -1, 0, 0].min() >= 8 and p[~mask].sum() == 0
    assert torch.all(p.sum(1) == 1)
    assert torch.equal(z, 1 - 2 * (x[:, -1, 0, 0] % 2))
    path = store.root / "replay" / f"{shard.key}.npz"
    with np.load(path) as arrays:
        legacy = {k: arrays[k] for k in arrays.files if k != "tactics"}
    np.savez_compressed(path, **legacy)
    replay = Replay(store, "r", 16)
    assert not replay.exercises(0)
    assert replay.sample(8, np.random.default_rng(17), "cpu", 0.5)[0].shape == x.shape


def test_training_window_uses_only_completed_self_play(store: Store) -> None:
    c = PROFILES["improved"]
    assert training_window(store, "r", 99, c) == (c, {})
    with store.connect(True) as db:
        db.executemany(
            "INSERT INTO games(id,run,source,ordinal,plies,reason) VALUES(?,?,?,?,?,?)",
            [
                (str(i), "r", "self", i, 240, "THREEFOLD_REPETITION" if i <= 70 else "CHECKMATE")
                for i in range(1, 101)
            ]
            + [
                ("other", "r", "anchor", 42, 800, "CHECKMATE"),
                ("future", "r", "self", 101, 500, "CHECKMATE"),
            ],
        )
    tuned, evidence = training_window(store, "r", 152, c)
    assert evidence["repetition"] == 0.7
    assert tuned.updates == 5 and tuned.warm_plies == 50 and tuned.repetition_penalty == 0.95
    assert training_window(store, "r", 100, c)[0] == tuned
    assert training_window(store, "r", 100, TrainConfig()) == (TrainConfig(), {})
    assert training_window(store, "new-branch", 100, c) == (c, {})
    assert c.updates == 4 and c.warm_plies == 40


def test_batching_results_and_draining() -> None:
    model = Inference(Network(16, 1))
    state = Position().encode()
    expected = model.predict(state)
    batcher = Batcher(model, 2)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(batcher.predict, state) for _ in range(2)]
            for job in jobs:
                logits, value = job.result(timeout=5)
                np.testing.assert_allclose(logits, expected[0], atol=1e-5)
                assert value == pytest.approx(expected[1], abs=1e-5)
        batcher.retire(None)
        batcher.predict(state)
        assert batcher.positions == 3 and 1 <= batcher.mean_batch <= 2
    finally:
        batcher.close()
    assert not batcher.thread.is_alive()


def test_training_preview_and_explicit_continuation(
    store: Store, trained: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio = Studio(store)
    start = Mock()
    monkeypatch.setattr(studio.jobs, "start", start)
    try:
        preview = studio.dispatch(Command(action="tune"))
        assert preview["key"] == trained
        assert preview["improved"]["updates"] == 4 and preview["saved"]["updates"] == 1
        assert preview["improved"]["blocks"] == 1
        start.assert_not_called()
        config = TrainConfig.model_validate(preview["improved"] | {"games": 7})
        studio.dispatch(Command(action="continue", config=config, key=trained))
        start.assert_called_once_with(
            "train", dict(config=config.model_dump(), resume=trained, branch=False)
        )
        with pytest.raises(ValueError, match="changed"):
            studio.dispatch(Command(action="continue", config=config, key="best"))
        with pytest.raises(ValueError, match="architecture"):
            studio.dispatch(Command(action="continue", config=TrainConfig(blocks=3), key=trained))
        studio.dispatch(Command(action="continue"))
        assert start.call_args.args[1]["config"] == preview["saved"]
    finally:
        studio.close()


def test_legacy_benchmark_and_flags(store: Store) -> None:
    old_training = TrainConfig.saved('{"games":1000,"blocks":3}')
    assert not old_training.mate_guard
    assert old_training.improved().mate_guard
    assert old_training.improved().games == 1000
    assert store.settings().benchmark.mate_guard
    old = store.settings().model_dump()
    del old["benchmark"]["mate_guard"]
    store.execute("INSERT OR REPLACE INTO settings VALUES (1,?)", (json.dumps(old),))
    assert not store.settings().benchmark.mate_guard
    assert Benchmark().mate_guard
    args = parser().parse_args(
        ["train", "--resume", "latest", "--improve", "--no-auto-tune", "--partner-factor", "2"]
    )
    assert args.improve and args.auto_tune is False and args.mate_guard is None
    with pytest.raises(ValidationError):
        TrainConfig(tactical_fraction=0.25, mate_guard=False)
    with pytest.raises(ValidationError):
        TrainConfig(partner_factor=3, simulations=40000)
    assert TrainConfig(device="cuda").improved().workers == 4
