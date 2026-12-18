"""PUCT with node values expressed for the player about to move."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import chess
import numpy as np

from .domain import Position, reward
from .ml import Predictor, State


@dataclass(slots=True)
class Node:
    prior: float = 1.0
    visits: int = 0
    total: float = 0.0
    children: dict[chess.Move, Node] = field(default_factory=dict)

    def select(self, cpuct: float) -> tuple[chess.Move, Node]:
        factor = cpuct * math.sqrt(self.visits + 1)

        def score(item: tuple[chess.Move, Node]) -> float:
            child = item[1]
            return -child.total / max(1, child.visits) + factor * child.prior / (1 + child.visits)

        return max(self.children.items(), key=score)


@dataclass
class SearchResult:
    moves: list[chess.Move]
    policy: State
    value: float

    def choose(self, rng: np.random.Generator, temperature: float = 0) -> chess.Move:
        if not self.moves:
            raise ValueError("Terminal position")
        if temperature == 0:
            return self.moves[int(self.policy.argmax())]
        p = (self.policy.astype(np.float64) / self.policy.max()) ** (1 / temperature)
        return self.moves[int(rng.choice(len(p), p=p / p.sum()))]


class Search:
    def __init__(
        self,
        model: Predictor,
        simulations: int,
        cpuct: float = 1.5,
        check: Callable[[], None] | None = None,
    ):
        if simulations < 1:
            raise ValueError("At least one search simulation is required")
        self.model = model
        self.simulations = simulations
        self.cpuct = cpuct
        self.check = check

    def expand(self, node: Node, board: chess.Board) -> float:
        position = Position(board)
        if result := position.outcome():
            return reward(result, board.turn)
        legal = position.legal()
        logits, value = self.model.predict(position.encode())
        scores = logits[list(legal)].astype(np.float64)
        if not np.isfinite(scores).all() or not math.isfinite(value):
            raise ValueError("Non-finite network output")
        p = np.exp(scores - scores.max())
        node.children = {
            m: Node(float(w)) for m, w in zip(legal.values(), p / p.sum(), strict=True)
        }
        return value

    def run(
        self,
        board: chess.Board,
        rng: np.random.Generator | None = None,
        noise: float = 0,
        alpha: float = 0.3,
    ) -> SearchResult:
        root = Node()
        value = self.expand(root, board)
        if not root.children:
            return SearchResult([], np.zeros(0, dtype=np.float32), value)
        if noise and rng is not None:
            sample = rng.dirichlet(np.full(len(root.children), alpha))
            for child, w in zip(root.children.values(), sample, strict=True):
                child.prior = (1 - noise) * child.prior + noise * float(w)
        scratch = board.copy(stack=True)
        for _ in range(self.simulations):
            if self.check:
                self.check()
            path = [root]
            node = root
            while node.children:
                move, node = node.select(self.cpuct)
                scratch.push(move)
                path.append(node)
            value = self.expand(node, scratch)
            for visited in reversed(path):
                visited.visits += 1
                visited.total += value
                value = -value
                if visited is not root:
                    scratch.pop()
        visits = np.array([child.visits for child in root.children.values()], dtype=np.float32)
        return SearchResult(list(root.children), visits / visits.sum(), root.total / root.visits)
