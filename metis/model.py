from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from metis.settings import play_checkpoint
from metis.tokenizer import CHARACTERS, NUM_MOVES, SEQUENCE_LENGTH


@dataclass
class ModelConfig:
    dim: int = 64
    layers: int = 2
    heads: int = 4
    bins: int = 128  # win-probability bins, as in ChessBench


class BoardEncoder(nn.Module):
    """Transformer encoder over the 77 board tokens, plus any extra tokens a head appends."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(len(CHARACTERS), config.dim)
        self.position_embedding = nn.Parameter(torch.zeros(SEQUENCE_LENGTH, config.dim))
        nn.init.normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            config.dim, config.heads, 4 * config.dim, dropout=0.0, batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.dim)

    def forward(self, board_tokens: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        """board_tokens is [B, 77] ids, extra is [B, k, dim] embeddings. Returns [B, 77 + k, dim]."""
        x = self.token_embedding(board_tokens) + self.position_embedding
        if extra is not None:
            x = torch.cat([x, extra], dim=1)
        return self.norm(self.layers(x))


class ActionValueNet(nn.Module):
    """Predicts the bin of Stockfish's win probability for the side to move after one move."""

    arch = "action_value"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = BoardEncoder(config)
        self.move_embedding = nn.Embedding(NUM_MOVES, config.dim)
        self.head = nn.Linear(config.dim, config.bins)
        edges = torch.linspace(0.0, 1.0, config.bins + 1)
        self.register_buffer("bin_centres", (edges[:-1] + edges[1:]) / 2, persistent=False)

    def forward(self, board_tokens: torch.Tensor, move_ids: torch.Tensor) -> torch.Tensor:
        """Returns bin logits, [B, bins]."""
        move = self.move_embedding(move_ids).unsqueeze(1)
        return self.head(self.encoder(board_tokens, move)[:, -1])

    def win_probs(self, board_tokens: torch.Tensor, move_ids: torch.Tensor) -> torch.Tensor:
        """Expected win probability, [B]: the bin centres weighted by their probabilities."""
        return self(board_tokens, move_ids).softmax(-1) @ self.bin_centres


class BestMoveNet(nn.Module):
    """Predicts a move for the side to move from the same board encoder."""

    arch = "best_move"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = BoardEncoder(config)
        self.head = nn.Linear(config.dim, NUM_MOVES)

    def forward(self, board_tokens: torch.Tensor) -> torch.Tensor:
        """Returns move logits, [B, NUM_MOVES]."""
        return self.head(self.encoder(board_tokens)[:, 0])


ARCHITECTURES = {ActionValueNet.arch: ActionValueNet, BestMoveNet.arch: BestMoveNet}


def build_net(arch: str, config: ModelConfig) -> ActionValueNet | BestMoveNet:
    try:
        return ARCHITECTURES[arch](config)
    except KeyError:
        raise ValueError(f"unknown architecture {arch!r}, expected one of {tuple(ARCHITECTURES)}") from None


def save_checkpoint(net: ActionValueNet | BestMoveNet, path: Path) -> None:
    torch.save({"arch": net.arch, "config": asdict(net.config), "state_dict": net.state_dict()}, path)


def load_net(device: torch.device, path: Path | None = None, seed: int = 0) -> ActionValueNet | BestMoveNet:
    """Loads the checkpoint at path, by default the one from settings, or builds seeded random weights."""
    path = play_checkpoint() if path is None else path
    if path.exists():
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        arch = checkpoint.get("arch", ActionValueNet.arch)
        net = build_net(arch, ModelConfig(**checkpoint["config"]))
        net.load_state_dict(checkpoint["state_dict"])
    else:
        torch.manual_seed(seed)
        net = ActionValueNet(ModelConfig())
    return net.to(device).eval()
