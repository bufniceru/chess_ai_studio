"""Standard chess and representation version 1. See docs/protocol.md."""

import io

import chess
import chess.pgn
import numpy as np
from numpy.typing import NDArray

ENCODING = 1
ACTIONS = 1
PLANES = 119
SIZE = 64 * 73
RAYS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
KNIGHTS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
UNDER = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def orient(square: int, white: bool) -> int:
    return square if white else square ^ 56


def action(move: chess.Move, white: bool) -> int:
    a, b = orient(move.from_square, white), orient(move.to_square, white)
    dx, dy = b % 8 - a % 8, b // 8 - a // 8
    if move.promotion in UNDER:
        kind = 64 + 3 * UNDER.index(move.promotion) + (dx + 1)
    elif (dx, dy) in KNIGHTS:
        kind = 56 + KNIGHTS.index((dx, dy))
    else:
        n = max(abs(dx), abs(dy))
        kind = 7 * RAYS.index((dx // n, dy // n)) + n - 1
    return a * 73 + kind


class Position:
    def __init__(self, board: chess.Board | None = None):
        self.board = board if board is not None else chess.Board()

    def legal(self) -> dict[int, chess.Move]:
        return {action(m, self.board.turn): m for m in self.board.legal_moves}

    def decode(self, index: int) -> chess.Move:
        if (move := self.legal().get(index)) is None:
            raise ValueError("Action is illegal in this position")
        return move

    def outcome(self, claim: bool = True) -> chess.Outcome | None:
        # The earliest prospective threefold claim occurs after seven reversible plies.
        return self.board.outcome(claim_draw=claim and self.board.halfmove_clock >= 7)

    def encode(self) -> NDArray[np.float32]:
        x = np.zeros((PLANES, 8, 8), dtype=np.float32)
        board = self.board.copy(stack=True)
        side = board.turn
        x[112].fill(float(side))
        for i, color in enumerate((side, not side)):
            x[113 + i * 2].fill(float(board.has_kingside_castling_rights(color)))
            x[114 + i * 2].fill(float(board.has_queenside_castling_rights(color)))
        if board.ep_square is not None:
            x[117].flat[orient(board.ep_square, side)] = 1
        x[118].fill(min(board.halfmove_clock, 150) / 150)
        for t in range(8):
            base = t * 14
            for color in (side, not side):
                for piece in chess.PIECE_TYPES:
                    layer = x[base + (0 if side == color else 6) + piece - 1]
                    for sq in chess.scan_forward(board.pieces_mask(piece, color)):
                        layer.flat[orient(sq, side)] = 1
            if board.halfmove_clock >= 4 and board.is_repetition(2):
                x[base + 12].fill(1)
                if board.is_repetition(3):
                    x[base + 13].fill(1)
            if not board.move_stack:
                break
            board.pop()
        return x


def reward(outcome: chess.Outcome, side: bool) -> int:
    if outcome.winner is None:
        return 0
    return 1 if outcome.winner == side else -1


def pgn(board: chess.Board, white: str, black: str, event: str) -> str:
    game = chess.pgn.Game.from_board(board)
    outcome = Position(board).outcome()
    game.headers.update(
        White=white,
        Black=black,
        Event=event,
        Result=outcome.result() if outcome else "*",
        Termination=outcome.termination.name if outcome else "unfinished",
    )
    return str(game)


def replay(text: str) -> list[str]:
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:
        raise ValueError("Unreadable game")
    board = game.board()
    result = [board.fen()]
    for m in game.mainline_moves():
        board.push(m)
        result.append(board.fen())
    return result
