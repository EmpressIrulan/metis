import io

import chess
import torch

from metis.tokenizer import MOVE_TO_ID
from metis.uci import choose_move, main

MIDDLEGAME_FEN = "r1bqkb1r/ppp2p1p/2np1np1/4pP2/4P3/2NP4/PPP3PP/R1BQKBNR w KQkq e6 0 6"
PROMOTION_FEN = "8/P7/8/8/8/8/8/k6K w - - 0 1"
CHECKMATE_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
REPETITION_HISTORY = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]


class FakeActionValueNet:
    def __init__(self, scores):
        self.scores = {MOVE_TO_ID[uci]: score for uci, score in scores.items()}

    def win_probs(self, board_tokens, move_ids):
        return torch.tensor(
            [self.scores.get(int(move_id), 0.0) for move_id in move_ids],
            dtype=torch.float32,
            device=move_ids.device,
        )


def run(*commands):
    stdout = io.StringIO()
    main(io.StringIO("\n".join(commands) + "\n"), stdout)
    return stdout.getvalue().splitlines()


def bestmove(lines):
    return next(line.split()[1] for line in lines if line.startswith("bestmove "))


def test_handshake():
    assert run("uci", "isready", "quit") == [
        "id name metis",
        "id author metis contributors",
        "uciok",
        "readyok",
    ]


def test_opening_move_is_legal():
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    move = bestmove(run("position startpos moves e2e4 e7e5", "go", "quit"))
    assert chess.Move.from_uci(move) in board.legal_moves


def test_fen_move_is_legal():
    board = chess.Board(MIDDLEGAME_FEN)
    assert board.has_castling_rights(chess.WHITE)
    assert board.ep_square is not None
    move = bestmove(run(f"position fen {MIDDLEGAME_FEN}", "go", "quit"))
    assert chess.Move.from_uci(move) in board.legal_moves


def test_promotion_move_is_legal():
    board = chess.Board(PROMOTION_FEN)
    assert any(move.promotion for move in board.legal_moves)
    move = bestmove(run(f"position fen {PROMOTION_FEN}", "go", "quit"))
    assert chess.Move.from_uci(move) in board.legal_moves


def test_checkmate_has_no_move():
    assert bestmove(run(f"position fen {CHECKMATE_FEN}", "go", "quit")) == "0000"


def test_action_value_avoids_immediate_threefold_repetition():
    board = chess.Board()
    for uci in REPETITION_HISTORY:
        board.push_uci(uci)
    repeating = chess.Move.from_uci("f6g8")
    board.push(repeating)
    assert board.can_claim_threefold_repetition()
    board.pop()
    fen = board.fen()

    net = FakeActionValueNet({"f6g8": 0.9, "e7e5": 0.7})
    move = choose_move(net, board, torch.device("cpu"))
    assert move == chess.Move.from_uci("e7e5")
    assert board.fen() == fen
    assert len(board.move_stack) == len(REPETITION_HISTORY)
