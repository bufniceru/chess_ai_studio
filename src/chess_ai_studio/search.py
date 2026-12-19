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
    tactical: bool = False

    def choose(self, rng: np.random.Generator, temperature: float = 0) -> chess.Move:
        if not self.moves:
            raise ValueError("Terminal position")
        if temperature == 0:
            return self.moves[int(self.policy.argmax())]
        p = (self.policy.astype(np.float64) / self.policy.max()) ** (1 / temperature)
        return self.moves[int(rng.choice(len(p), p=p / p.sum()))]


def mating_moves(board: chess.Board) -> list[chess.Move]:
    """Prove mate by actually making legal moves, including special moves."""
    mates = []
    for move in board.legal_moves:
        board.push(move)
        try:
            if board.is_checkmate():
                mates.append(move)
        finally:
            board.pop()
    return mates


def prepare_root(
    board: chess.Board,
    root: Node,
    guard: bool,
    penalty: float,
    check: Callable[[], None] | None = None,
) -> bool:
    """Constrain the search, retaining all legal actions in the training mask."""
    if not guard and not penalty:
        return False
    mates = mating_moves(board) if guard else []
    if mates:
        root.children = {move: root.children[move] for move in mates}
        tactical = True
    else:
        safe = {}
        for move, child in root.children.items():
            if check:
                check()
            board.push(move)
            try:
                # Claimable draws end the game before any hypothetical reply.
                if guard and mating_moves(board) and not Position(board).outcome():
                    continue
                if penalty and board.halfmove_clock >= 4 and board.is_repetition(2):
                    child.prior *= 1 - penalty
                safe[move] = child
            finally:
                board.pop()
        tactical = bool(safe) and len(safe) < len(root.children)
        # If every move loses, still play out a legal game.
        if safe:
            root.children = safe
    mass = sum(child.prior for child in root.children.values())
    for child in root.children.values():
        child.prior = child.prior / mass if mass else 1 / len(root.children)
    return tactical


class Search:
    def __init__(
        self,
        model: Predictor,
        simulations: int,
        cpuct: float = 1.5,
        check: Callable[[], None] | None = None,
        *,
        mate_guard: bool = True,
        repetition_penalty: float = 0,
    ):
        if simulations < 1:
            raise ValueError("At least one search simulation is required")
        self.model = model
        self.simulations = simulations
        self.cpuct = cpuct
        self.check = check
        self.mate_guard = mate_guard
        self.repetition_penalty = repetition_penalty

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
        legal = root.children
        tactical = prepare_root(scratch, root, self.mate_guard, self.repetition_penalty, self.check)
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
        visits = np.array([child.visits for child in legal.values()], dtype=np.float32)
        return SearchResult(list(legal), visits / visits.sum(), root.total / root.visits, tactical)
