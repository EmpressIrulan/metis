"""FEN and move tokens in the layout of DeepMind's searchless_chess.

A board is 77 tokens: side to move, the 64 squares from a8 to h1, castling
rights padded to 4, the en passant square or 2 blanks, then the halfmove and
fullmove clocks each padded to 3 characters. Matching their layout and move
order keeps the ChessBench action ids usable as they are.
"""

import chess
import numpy as np

CHARACTERS = "0123456789abcdefghpnrkqPBNRQKw."
_INDEX = {c: i for i, c in enumerate(CHARACTERS)}
_BLANK = _INDEX["."]
SEQUENCE_LENGTH = 77


def tokenize(fen: str) -> np.ndarray:
    board, side, castling, en_passant, halfmoves, fullmoves = fen.split(" ")
    ids = [_INDEX[side]]
    for c in board.replace("/", ""):
        ids.extend([_BLANK] * int(c) if c.isdigit() else [_INDEX[c]])
    ids.extend(_padded("" if castling == "-" else castling, 4))
    ids.extend(_padded("" if en_passant == "-" else en_passant, 2))
    ids.extend(_padded(halfmoves, 3))
    ids.extend(_padded(fullmoves, 3))
    if len(ids) != SEQUENCE_LENGTH:
        raise ValueError(f"{fen!r} gives {len(ids)} tokens, expected {SEQUENCE_LENGTH}")
    return np.asarray(ids, dtype=np.uint8)


def _padded(field: str, width: int) -> list[int]:
    return [_INDEX[c] for c in field] + [_BLANK] * (width - len(field))


def _all_moves() -> tuple[str, ...]:
    # Every queen or knight move between two squares covers all other pieces,
    # castling included, since castling is written as the king's move.
    moves = []
    board = chess.BaseBoard.empty()
    for square in chess.SQUARES:
        targets = []
        for symbol in "QN":
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
            targets += board.attacks(square)
        board.remove_piece_at(square)
        moves += [chess.square_name(square) + chess.square_name(t) for t in targets]
    files = "abcdefgh"
    for rank, next_rank in (("2", "1"), ("7", "8")):
        for i, file in enumerate(files):
            for next_file in (file, files[i - 1] if i > 0 else None, files[i + 1] if i < 7 else None):
                if next_file:
                    moves += [f"{file}{rank}{next_file}{next_rank}{p}" for p in "qrbn"]
    return tuple(moves)


MOVES = _all_moves()
MOVE_TO_ID = {move: i for i, move in enumerate(MOVES)}
NUM_MOVES = len(MOVES)
