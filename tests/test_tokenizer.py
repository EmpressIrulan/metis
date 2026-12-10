import random

import chess
import pytest

from metis.tokenizer import CHARACTERS, MOVE_TO_ID, MOVES, NUM_MOVES, SEQUENCE_LENGTH, tokenize


def as_text(fen: str) -> str:
    return "".join(CHARACTERS[i] for i in tokenize(fen))


@pytest.mark.parametrize(
    "fen, expected",
    [
        (
            chess.STARTING_FEN,
            "w" "rnbqkbnr" "pppppppp" + "." * 32 + "PPPPPPPP" "RNBQKBNR" "KQkq" ".." "0.." "1..",
        ),
        (
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w Kq f6 0 3",
            "w" "rnbqkbnr" "ppp.p.pp" "........" "...pPp.." + "." * 16 + "PPPP.PPP" "RNBQKBNR"
            "Kq.." "f6" "0.." "3..",
        ),
        (
            "8/8/8/4k3/8/8/4K3/8 b - - 49 123",
            "b" + "." * 28 + "k..." + "." * 20 + "K..." + "." * 8 + "...." ".." "49." "123",
        ),
    ],
)
def test_known_fens(fen, expected):
    assert len(expected) == SEQUENCE_LENGTH
    assert as_text(fen) == expected


def test_move_list_size():
    assert NUM_MOVES == len(set(MOVES)) == 1968
    assert all(MOVE_TO_ID[move] == i for i, move in enumerate(MOVES))


def sample_positions():
    fens = [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # castling both ways
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1",  # promotions with and without capture
        "1n2k3/P7/8/8/8/8/7p/4K1N1 b - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # en passant
    ]
    rng = random.Random(0)
    board = chess.Board()
    while len(fens) < 500:
        moves = list(board.legal_moves)
        if not moves:
            board = chess.Board()
            continue
        board.push(rng.choice(moves))
        fens.append(board.fen())
    return fens


def test_move_list_covers_legal_moves():
    for fen in sample_positions():
        board = chess.Board(fen)
        assert len(tokenize(fen)) == SEQUENCE_LENGTH
        for move in board.legal_moves:
            assert move.uci() in MOVE_TO_ID, (fen, move.uci())
