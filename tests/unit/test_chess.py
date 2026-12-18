import random

import chess
import numpy as np
import pytest

from chess_ai_studio.domain import PLANES, SIZE, Position, action, orient, pgn, replay, reward


@pytest.mark.parametrize(
    ("fen", "reason"),
    [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "CHECKMATE"),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "STALEMATE"),
        ("7k/8/6K1/8/8/8/8/8 b - - 0 1", "INSUFFICIENT_MATERIAL"),
        ("7k/8/6K1/8/8/8/8/R7 w - - 99 80", "FIFTY_MOVES"),
        ("7k/8/6K1/8/8/8/8/R7 w - - 150 80", "SEVENTYFIVE_MOVES"),
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 150 80", "CHECKMATE"),
    ],
)
def test_terminal(fen: str, reason: str) -> None:
    result = Position(chess.Board(fen)).outcome()
    assert result and result.termination.name == reason
    assert reward(result, chess.BLACK) == (-1 if reason == "CHECKMATE" else 0)
    assert reward(result, chess.WHITE) == -reward(result, chess.BLACK)


def test_repetition_claim_and_automatic() -> None:
    p = Position()
    for i, m in enumerate(["g1f3", "g8f6", "f3g1", "f6g8"] * 4, 1):
        p.board.push_uci(m)
        if i == 4:
            assert p.encode()[12].all()
        if i == 7:
            result = p.outcome()
            assert result and result.termination == chess.Termination.THREEFOLD_REPETITION
            assert p.outcome(False) is None
        if i == 8:
            assert p.encode()[13].all()
    result = p.outcome(False)
    assert result and result.termination == chess.Termination.FIVEFOLD_REPETITION
    assert len(p.board.move_stack) == 16


@pytest.mark.parametrize(
    "fen",
    [
        chess.STARTING_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/1p6/R1R1K3 b - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
    ],
)
def test_mapping(fen: str) -> None:
    p = Position(chess.Board(fen))
    legal = p.legal()
    assert len(legal) == p.board.legal_moves.count()
    if "1P6" in fen or "1p6" in fen:
        assert sum(bool(m.promotion) for m in legal.values()) == 12
    if "d6" in fen:
        assert any(p.board.is_en_passant(m) for m in legal.values())
    if fen.startswith("r3k2r"):
        assert sum(p.board.is_castling(m) for m in legal.values()) == 2
    for i, m in legal.items():
        assert 0 <= i < SIZE and p.decode(i) == m
    with pytest.raises(ValueError):
        p.decode(-1)


def test_orientation_and_history() -> None:
    p = Position()
    assert len(p.legal()) == 20
    assert (
        action(chess.Move.from_uci("e2e4"), True)
        == action(chess.Move.from_uci("e7e5"), False)
        == 12 * 73 + 1
    )
    assert orient(orient(42, False), False) == 42
    p.board.push_uci("e2e4")
    x = p.encode()
    assert x.shape == (PLANES, 8, 8)
    assert x[0, 1, 4] == 1 and x[6, 4, 4] == 1
    assert x[14 + 6, 6, 4] == 1
    assert not x[112].any() and x[113:117].all() and x[117, 5, 4] == 1
    p.board.push_uci("g8f6")
    assert p.encode()[118, 0, 0] == pytest.approx(1 / 150)
    assert replay(pgn(p.board, "W", "B", "Test"))[-1] == p.board.fen()


def test_mirrored_positions() -> None:
    rng = random.Random(44)
    p = Position()
    for _ in range(50):
        mirror = Position(p.board.mirror())
        assert sorted(p.legal()) == sorted(mirror.legal())
        assert np.array_equal(p.encode()[:12], mirror.encode()[:12])
        if p.outcome():
            break
        p.board.push(rng.choice(list(p.board.legal_moves)))
