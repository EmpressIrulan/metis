"""UCI front end so a chess GUI can play the network."""

import sys

import chess
import torch

from metis.model import ActionValueNet, BestMoveNet, load_net
from metis.tokenizer import MOVE_TO_ID, tokenize


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _triggers_repetition_draw(board: chess.Board, move: chess.Move) -> bool:
    """Whether pushing move immediately allows a threefold claim or causes fivefold repetition."""
    board.push(move)
    try:
        return board.is_fivefold_repetition() or board.can_claim_threefold_repetition()
    finally:
        board.pop()


def choose_move(
    net: ActionValueNet | BestMoveNet, board: chess.Board, device: torch.device
) -> chess.Move | None:
    """Return the legal move scored highest by the network."""
    moves = list(board.legal_moves)
    if not moves:
        return None
    tokens = torch.from_numpy(tokenize(board.fen())).long().to(device)
    move_ids = torch.tensor([MOVE_TO_ID[move.uci()] for move in moves], device=device)
    with torch.inference_mode():
        if isinstance(net, BestMoveNet):
            logits = net(tokens.unsqueeze(0))[0]
            scores = logits[move_ids]
        else:
            # One batch keeps the whole move list on the GPU in a single forward pass.
            scores = net.win_probs(tokens.repeat(len(moves), 1), move_ids)
            # DeepMind's searchless_chess workaround: cap moves that immediately
            # repeat the position at a draw's 0.5 win probability. BestMoveNet's
            # scores are unnormalised logits, not win probabilities, so it is skipped.
            for i, move in enumerate(moves):
                if _triggers_repetition_draw(board, move):
                    scores[i] = scores[i].clamp(max=0.5)
    return moves[int(scores.argmax())]


def _position(tokens: list[str]) -> chess.Board:
    if tokens[:1] == ["startpos"]:
        board = chess.Board()
        rest = tokens[1:]
    elif tokens[:1] == ["fen"]:
        board = chess.Board(" ".join(tokens[1:7]))
        rest = tokens[7:]
    else:
        return chess.Board()
    if rest[:1] == ["moves"]:
        for uci in rest[1:]:
            board.push_uci(uci)
    return board


def main(stdin=sys.stdin, stdout=sys.stdout) -> None:
    """Run the UCI loop until quit or end of input."""
    device = _device()
    net = None
    board = chess.Board()

    def reply(text: str) -> None:
        print(text, file=stdout, flush=True)

    for line in stdin:
        tokens = line.split()
        if not tokens:
            continue
        command, args = tokens[0], tokens[1:]
        if command == "uci":
            reply("id name metis")
            reply("id author metis contributors")
            reply("uciok")
        elif command == "isready":
            if net is None:
                net = load_net(device)
            reply("readyok")
        elif command == "ucinewgame":
            board = chess.Board()
        elif command == "position":
            board = _position(args)
        elif command == "go":
            if net is None:
                net = load_net(device)
            best = choose_move(net, board, device)
            reply(f"bestmove {best.uci() if best else '0000'}")
        elif command == "quit":
            break


if __name__ == "__main__":
    main()
