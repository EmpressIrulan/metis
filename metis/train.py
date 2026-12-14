"""Train the action-value or best-move network on ChessBench data."""

import argparse
import math
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from metis import settings
from metis.bag import BagReader, decode_action_value, decode_behavioral_cloning, file_for_test_set
from metis.model import ActionValueNet, BestMoveNet, ModelConfig, build_net
from metis.tokenizer import MOVE_TO_ID, tokenize

TASKS = ("action_value", "best_move")


def parse_until(value: str) -> tuple[int, int]:
    """Parse a 24-hour local time in HH:MM format into (hour, minute)."""
    match = re.fullmatch(r"(\d{2}):(\d{2})", value)
    if not match:
        raise ValueError(f"invalid until time {value!r}, expected HH:MM (24-hour)")
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23 or minute > 59:
        raise ValueError(f"invalid until time {value!r}, expected HH:MM (24-hour)")
    return hour, minute


def validate_deadline(time_limit: float | None, until: str | None) -> None:
    if time_limit is not None and until is not None:
        raise ValueError("time_limit and until are mutually exclusive")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be a positive number of seconds")
    if until is not None:
        parse_until(until)


def resolve_deadline(config: "TrainConfig") -> float | None:
    """Epoch timestamp when training should stop, or None without a deadline."""
    if config.time_limit is None and config.until is None:
        return None
    now = time.time()
    if config.time_limit is not None:
        return now + config.time_limit
    hour, minute = parse_until(config.until)
    current = datetime.fromtimestamp(now)
    deadline = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if deadline <= current:
        deadline += timedelta(days=1)
    return deadline.timestamp()


@dataclass
class TrainConfig:
    task: str = "action_value"
    batch_size: int = 256
    learning_rate: float = 1e-3
    steps: int = 10_000
    seed: int = 0
    workers: int = 4
    eval_records: int = 10_000
    log_every: int = 100
    eval_every: int = 1_000
    save_every: int = 500
    time_limit: float | None = None
    until: str | None = None
    train_dir: str = field(default_factory=lambda: str(settings.train_dir()))
    test_file: str | None = None
    checkpoint: str = field(default_factory=lambda: str(settings.play_checkpoint()))

    def __post_init__(self):
        validate_deadline(self.time_limit, self.until)
        if self.test_file is None:
            test_set = "behavioral_cloning" if self.task == "best_move" else "action_value"
            self.test_file = str(file_for_test_set(test_set))


def win_prob_bin(prob: float, bins: int) -> int:
    """Index of the equal-width win-probability bin containing prob."""
    return min(max(int(prob * bins), 0), bins - 1)


class ShuffledIndices(Sampler):
    """A seeded shuffle of range(total), optionally skipping a prefix to resume."""

    def __init__(self, total: int, seed: int, skip: int = 0):
        self._order = np.random.default_rng(seed).permutation(total)
        self._skip = skip

    def __iter__(self):
        for i in range(self._skip, len(self._order)):
            yield int(self._order[i])

    def __len__(self) -> int:
        return len(self._order) - self._skip


class BagDataset(Dataset):
    """Random access to decoded records across one or more .bag files."""

    def __init__(self, paths: list[str | Path]):
        self._paths = [Path(path) for path in paths]
        if not self._paths:
            raise ValueError("at least one .bag file is needed")
        self._readers: dict[int, BagReader] = {}
        counts = []
        for path in self._paths:
            with BagReader(path) as bag:
                counts.append(len(bag))
        self._ends = np.cumsum(counts, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._ends[-1])

    def _reader(self, shard: int) -> BagReader:
        if shard not in self._readers:
            self._readers[shard] = BagReader(self._paths[shard])
        return self._readers[shard]

    def __getstate__(self):
        # DataLoader workers open their own mmap; cached readers cannot be pickled.
        state = self.__dict__.copy()
        state["_readers"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _record(self, index: int) -> tuple[Path, int, bytes]:
        if not 0 <= index < len(self):
            raise IndexError(f"record {index} out of range for {len(self)} records")
        shard = int(np.searchsorted(self._ends, index, side="right"))
        start = int(self._ends[shard - 1]) if shard else 0
        local_index = index - start
        return self._paths[shard], local_index, self._reader(shard)[local_index]

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()


class ActionValueDataset(BagDataset):
    """Random access to action-value .bag shards."""

    def __init__(self, shard_paths: list[str | Path], bins: int):
        super().__init__(shard_paths)
        self._bins = bins

    def __getitem__(self, index: int):
        path, local_index, record = self._record(index)
        fen, move, prob = decode_action_value(record)
        if move not in MOVE_TO_ID:
            raise ValueError(f"{path}: move {move!r} at record {local_index} is unknown")
        return tokenize(fen), MOVE_TO_ID[move], win_prob_bin(prob, self._bins), np.float32(prob)


class BestMoveDataset(BagDataset):
    """Random access to behavioral-cloning .bag files."""

    def __getitem__(self, index: int):
        path, local_index, record = self._record(index)
        fen, move = decode_behavioral_cloning(record)
        if move not in MOVE_TO_ID:
            raise ValueError(f"{path}: move {move!r} at record {local_index} is unknown")
        return tokenize(fen), MOVE_TO_ID[move]


def find_shards(directory: str | Path) -> list[Path]:
    """All action-value training shards in directory, sorted by name."""
    shards = sorted(Path(directory).glob("action_value-*.bag"))
    if not shards:
        raise FileNotFoundError(f"no action_value-*.bag shards found in {directory}")
    return shards


def find_best_move_file(directory: str | Path) -> Path:
    """The behavioral-cloning training .bag file in directory."""
    path = Path(directory) / "behavioral_cloning_data.bag"
    if not path.exists():
        raise FileNotFoundError(f"no behavioral_cloning_data.bag found in {directory}")
    return path


def git_state(repo_root: Path = settings.REPO_ROOT) -> tuple[str, bool]:
    """Return the current git commit and whether the working tree has changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return commit, dirty


def save_checkpoint(
    path: Path,
    net: ActionValueNet | BestMoveNet,
    optimizer: torch.optim.Optimizer,
    model_config: ModelConfig,
    config: TrainConfig,
    shards: list[Path],
    test_file: Path,
    step: int,
    samples_seen: int,
) -> None:
    """Write a checkpoint that UCI can play and training can resume from."""
    commit, dirty = git_state()
    payload = {
        "arch": net.arch,
        "config": asdict(model_config),
        "state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "samples_seen": samples_seen,
        "git_commit": commit,
        "git_dirty": dirty,
        "settings": {
            "model": asdict(model_config),
            "train": asdict(config),
            "train_shards": [str(path) for path in shards],
            "test_file": str(test_file),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def evaluate(
    net: ActionValueNet | BestMoveNet,
    dataset: Dataset,
    config: TrainConfig,
    device: torch.device,
) -> tuple[float, float]:
    """Return cross-entropy loss and win-probability MAE or top-1 accuracy over dataset."""
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss()
    was_training = net.training
    net.eval()
    total_loss = 0.0
    total_metric = 0.0
    count = 0
    with torch.inference_mode():
        for batch in loader:
            if config.task == "action_value":
                tokens, moves, targets, probs = batch
                tokens = tokens.long().to(device, non_blocking=True)
                moves = moves.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = net(tokens, moves)
                loss = criterion(logits, targets)
                expected = logits.softmax(-1) @ net.bin_centres
                total_metric += (expected - probs.to(device)).abs().sum().item()
            else:
                tokens, moves = batch
                tokens = tokens.long().to(device, non_blocking=True)
                moves = moves.to(device, non_blocking=True)
                logits = net(tokens)
                loss = criterion(logits, moves)
                total_metric += (logits.argmax(-1) == moves).sum().item()
            total_loss += loss.item() * len(moves)
            count += len(moves)
    net.train(was_training)
    return total_loss / count, total_metric / count


def run_training(
    model_config: ModelConfig,
    config: TrainConfig,
    device: torch.device,
    fresh: bool = False,
) -> dict[str, float]:
    for name in ("batch_size", "steps", "eval_records", "log_every", "save_every"):
        if getattr(config, name) < 1:
            raise ValueError(f"{name} must be at least 1")
    if config.eval_every < 0:
        raise ValueError("eval_every must not be negative")
    if config.workers < 0:
        raise ValueError("workers must not be negative")
    if config.task not in TASKS:
        raise ValueError(f"unknown task {config.task!r}, expected one of {TASKS}")
    validate_deadline(config.time_limit, config.until)
    deadline = resolve_deadline(config)

    if config.task == "action_value":
        shards = find_shards(config.train_dir)
        train_data = ActionValueDataset(shards, model_config.bins)
    else:
        shards = [find_best_move_file(config.train_dir)]
        train_data = BestMoveDataset(shards)
    if len(train_data) < config.batch_size:
        raise ValueError(f"training data has {len(train_data)} records, fewer than batch size {config.batch_size}")
    test_file = Path(config.test_file)
    if config.task == "action_value":
        test_data = ActionValueDataset([test_file], model_config.bins)
    else:
        test_data = BestMoveDataset([test_file])
    eval_data = Subset(test_data, range(min(config.eval_records, len(test_data))))

    torch.manual_seed(config.seed)
    net = build_net(config.task, model_config).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    checkpoint_path = Path(config.checkpoint)
    step = 0
    samples_seen = 0

    if checkpoint_path.exists() and not fresh:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        checkpoint_arch = checkpoint.get("arch", ActionValueNet.arch)
        if checkpoint_arch != net.arch:
            raise ValueError(
                f"{checkpoint_path} holds a {checkpoint_arch} model, not {net.arch}; use --fresh to start a new run"
            )
        if checkpoint["config"] != asdict(model_config):
            raise ValueError(
                f"{checkpoint_path} has model config {checkpoint['config']}, "
                f"not {asdict(model_config)}; use --fresh to start a new run"
            )
        net.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        step = int(checkpoint["step"])
        samples_seen = int(checkpoint["samples_seen"])
        print(f"resumed from {checkpoint_path} at step {step}", flush=True)
    else:
        print(f"starting new run from {', '.join(str(path) for path in shards)}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    net.train()
    epoch = samples_seen // len(train_data)
    skip = samples_seen % len(train_data)
    window_start = time.perf_counter()
    window_loss = 0.0
    window_steps = 0
    stop = False
    while step < config.steps and not stop:
        sampler = ShuffledIndices(len(train_data), config.seed + epoch, skip)
        loader = DataLoader(
            train_data,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=config.workers,
            drop_last=True,
            pin_memory=device.type == "cuda",
        )
        for batch in loader:
            if config.task == "action_value":
                tokens, moves, targets, _ = batch
                moves = moves.long().to(device, non_blocking=True)
            else:
                tokens, moves = batch
                targets = moves
            tokens = tokens.long().to(device, non_blocking=True)
            targets = targets.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                logits = net(tokens, moves) if config.task == "action_value" else net(tokens)
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            step += 1
            samples_seen += len(targets)
            window_loss += loss.item()
            window_steps += 1

            if step % config.log_every == 0:
                elapsed = time.perf_counter() - window_start
                print(
                    f"step {step}/{config.steps} loss {window_loss / window_steps:.4f} "
                    f"{window_steps * config.batch_size / elapsed:.0f} pos/s",
                    flush=True,
                )
                window_start = time.perf_counter()
                window_loss = 0.0
                window_steps = 0

            reached_deadline = deadline is not None and time.time() >= deadline

            if config.eval_every and step % config.eval_every == 0 and step < config.steps and not reached_deadline:
                eval_loss, eval_metric = evaluate(net, eval_data, config, device)
                metric_name = "mae" if config.task == "action_value" else "accuracy"
                print(f"eval step {step} loss {eval_loss:.4f} {metric_name} {eval_metric:.4f}", flush=True)
                window_start = time.perf_counter()
                window_loss = 0.0
                window_steps = 0

            if step % config.save_every == 0 or step == config.steps or reached_deadline:
                save_checkpoint(
                    checkpoint_path,
                    net,
                    optimizer,
                    model_config,
                    config,
                    shards,
                    test_file,
                    step,
                    samples_seen,
                )

            if reached_deadline:
                print(f"deadline reached at step {step}", flush=True)
            if step >= config.steps or reached_deadline:
                stop = True
                break
        epoch += 1
        skip = 0

    eval_loss, eval_metric = evaluate(net, eval_data, config, device)
    metric_name = "mae" if config.task == "action_value" else "accuracy"
    print(f"eval step {step} loss {eval_loss:.4f} {metric_name} {eval_metric:.4f}", flush=True)
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"peak GPU memory {peak_gb:.2f} GiB", flush=True)
    train_data.close()
    test_data.close()
    return {"step": step, "eval_loss": eval_loss, f"eval_{metric_name}": eval_metric}


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid time limit {value!r}") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("time limit must be a positive number of seconds")
    return seconds


def _until_arg(value: str) -> str:
    try:
        parse_until(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value


def parse_args(argv=None) -> tuple[ModelConfig, TrainConfig, bool]:
    model_defaults = ModelConfig()
    train_defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default=train_defaults.task)
    parser.add_argument("--dim", type=int, default=model_defaults.dim)
    parser.add_argument("--layers", type=int, default=model_defaults.layers)
    parser.add_argument("--heads", type=int, default=model_defaults.heads)
    parser.add_argument("--bins", type=int, default=model_defaults.bins)
    parser.add_argument("--batch-size", type=int, default=train_defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=train_defaults.learning_rate)
    parser.add_argument("--steps", type=int, default=train_defaults.steps)
    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--workers", type=int, default=train_defaults.workers)
    parser.add_argument("--eval-records", type=int, default=train_defaults.eval_records)
    parser.add_argument("--log-every", type=int, default=train_defaults.log_every)
    parser.add_argument("--eval-every", type=int, default=train_defaults.eval_every)
    parser.add_argument("--save-every", type=int, default=train_defaults.save_every)
    deadline_group = parser.add_mutually_exclusive_group()
    deadline_group.add_argument(
        "--time-limit",
        type=_positive_seconds,
        default=train_defaults.time_limit,
        metavar="SECONDS",
        help="stop after the current step once SECONDS have elapsed since training started",
    )
    deadline_group.add_argument(
        "--until",
        type=_until_arg,
        default=train_defaults.until,
        metavar="HH:MM",
        help="stop after the current step at 24-hour local time HH:MM (next day if already past)",
    )
    parser.add_argument("--train-dir", default=train_defaults.train_dir)
    parser.add_argument("--test-file", default=None)
    parser.add_argument("--checkpoint", default=train_defaults.checkpoint)
    parser.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    args = parser.parse_args(argv)
    model_config = ModelConfig(dim=args.dim, layers=args.layers, heads=args.heads, bins=args.bins)
    config = TrainConfig(
        task=args.task,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        steps=args.steps,
        seed=args.seed,
        workers=args.workers,
        eval_records=args.eval_records,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        time_limit=args.time_limit,
        until=args.until,
        train_dir=args.train_dir,
        test_file=args.test_file,
        checkpoint=args.checkpoint,
    )
    return model_config, config, args.fresh


def main(argv=None) -> None:
    model_config, config, fresh = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; metis.train requires a GPU")
    run_training(model_config, config, torch.device("cuda"), fresh=fresh)


if __name__ == "__main__":
    main()
