import chess
import numpy as np
import pytest
import torch

from chess_ai_studio.domain import PLANES, SIZE, Position, action
from chess_ai_studio.ml import Inference, Network, State, losses
from chess_ai_studio.search import Search


class Fixed:
    def __init__(self, value: float, target: int = 0):
        self.value = value
        self.target = target

    def predict(self, state: State) -> tuple[State, float]:
        x = np.zeros(SIZE, dtype=np.float32)
        x[self.target] = 100
        return x, self.value


def test_puct_sign_and_mask() -> None:
    b = chess.Board()
    m = Search(Fixed(0.7), 1).run(b)
    assert m.value == pytest.approx(-0.7)
    assert m.policy.sum() == pytest.approx(1)
    assert m.moves and all(move in b.legal_moves for move in m.moves)
    assert not b.move_stack

    def seeded() -> State:
        return Search(Fixed(0), 16).run(b, np.random.default_rng(42), noise=0.8).policy

    assert np.array_equal(seeded(), seeded())


def test_mate_and_terminal() -> None:
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    mate = chess.Move.from_uci("f7g7")
    search = Search(Fixed(-0.5, action(mate, True)), 8)
    result = search.run(b)
    assert result.choose(np.random.default_rng(0)) == mate and result.value == 1
    b.push(mate)
    result = search.run(b)
    assert result.value == -1 and not result.moves
    with pytest.raises(ValueError):
        result.choose(np.random.default_rng(0))


def test_network_finite_masked_gradients() -> None:
    net = Network(16, 1)
    states = torch.randn(2, PLANES, 8, 8)
    logits, v = net(states)
    assert logits.shape == (2, 4672) and v.shape == (2,) and torch.all(abs(v) <= 1)
    logits.retain_grad()
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, list(Position().legal())] = True
    p = mask.float() / 20
    z = torch.tensor([1.0, -1.0])
    a, b = losses(logits, v, p, z, mask)
    assert torch.isfinite(a + b)
    (a + b).backward()
    assert logits.grad is not None and not logits.grad[~mask].any()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    p[0, 0] = 1
    with pytest.raises(ValueError):
        losses(logits, v, p, z, mask)
    assert len(Inference(net).batch([Position().encode()] * 2)) == 2
