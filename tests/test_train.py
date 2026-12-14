import io
import math
import struct
from dataclasses import asdict

import chess
import numpy as np
import pytest
import torch

from metis import settings
from metis.model import ActionValueNet, BestMoveNet, ModelConfig, load_net
from metis.tokenizer import MOVE_TO_ID, tokenize
from metis.train import (
    ActionValueDataset,
    BestMoveDataset,
    ShuffledIndices,
    TrainConfig,
    find_best_move_file,
    find_shards,
    main,
    parse_args,
    run_training,
    win_prob_bin,
)
from metis.uci import main as uci_main

RECORDS = [
    ("4r1k1/1p3pp1/p1p3rp/P1Qnq3/1PB5/4P3/5PPP/3R1RK1 b - - 5 27", "g6g4", 0.4098644115408538),
    ("4r1k1/6p1/pp4Pp/2pb4/5R2/3P4/PPK5/5R2 w - - 1 30", "f4f8", 0.0992517799624475),
    ("r2r2k1/1p3Rpp/p7/6q1/P1Q5/8/2P3PP/5R1K b - - 2 27", "b7b6", 0.0),
    ("r1bq1rk1/1ppnbppp/4pn2/p2p4/P7/1P2PN2/1BPPBPPP/RN1Q1RK1 w - - 0 8", "g2g3", 0.47884068475933794),
]


def varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def string(s):
    b = s.encode()
    return varint(len(b)) + b


def write_bag(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = [string(fen) + string(move) + struct.pack(">d", prob) for fen, move, prob in records]
    ends, end = [], 0
    for record in raw:
        end += len(record)
        ends.append(end)
    path.write_bytes(b"".join(raw) + struct.pack(f"<{len(ends)}Q", *ends))
    return path


def write_bc_bag(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = [string(fen) + move.encode() for fen, move in records]
    ends, end = [], 0
    for record in raw:
        end += len(record)
        ends.append(end)
    path.write_bytes(b"".join(raw) + struct.pack(f"<{len(ends)}Q", *ends))
    return path


@pytest.fixture
def tiny_data(tmp_path):
    train_dir = tmp_path / "train"
    write_bag(train_dir / "action_value-00000-of-00002_data.bag", RECORDS[:2])
    write_bag(train_dir / "action_value-00001-of-00002_data.bag", RECORDS[2:])
    test_file = write_bag(tmp_path / "test.bag", RECORDS[:2])
    return tmp_path, train_dir, test_file


@pytest.fixture
def tiny_best_move_data(tmp_path):
    train_dir = tmp_path / "bc_train"
    write_bc_bag(train_dir / "behavioral_cloning_data.bag", [(fen, move) for fen, move, _ in RECORDS])
    test_file = write_bc_bag(tmp_path / "bc_test.bag", [(fen, move) for fen, move, _ in RECORDS[:2]])
    return tmp_path, train_dir, test_file


def tiny_config(tmp_path, train_dir, test_file, **overrides):
    values = dict(
        batch_size=2,
        learning_rate=1e-3,
        steps=1,
        seed=0,
        workers=0,
        eval_records=2,
        log_every=1,
        eval_every=0,
        save_every=1,
        train_dir=str(train_dir),
        test_file=str(test_file),
        checkpoint=str(tmp_path / "ckpt" / "metis.pt"),
    )
    values.update(overrides)
    return TrainConfig(**values)


def test_win_prob_bin():
    for prob, bins, expected in [
        (0.0, 128, 0),
        (0.5, 128, 64),
        (1.0, 128, 127),
        (0.9999, 128, 127),
        (0.125, 8, 1),
    ]:
        assert win_prob_bin(prob, bins) == expected


def test_shuffled_indices_cover_all_records_and_skip_prefix():
    order = list(ShuffledIndices(20, seed=3))
    assert sorted(order) == list(range(20))
    assert order != list(range(20))
    assert list(ShuffledIndices(20, seed=3, skip=5)) == order[5:]


def test_dataset_reads_all_shards(tiny_data):
    _, train_dir, _ = tiny_data
    shards = find_shards(train_dir)
    assert [path.name for path in shards] == [
        "action_value-00000-of-00002_data.bag",
        "action_value-00001-of-00002_data.bag",
    ]
    dataset = ActionValueDataset(shards, bins=128)
    assert len(dataset) == len(RECORDS)
    for i, (fen, move, prob) in enumerate(RECORDS):
        tokens, move_id, target_bin, target_prob = dataset[i]
        assert np.array_equal(tokens, tokenize(fen))
        assert move_id == MOVE_TO_ID[move]
        assert target_bin == win_prob_bin(prob, 128)
        assert target_prob == pytest.approx(prob)
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    dataset.close()


def test_find_shards_requires_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_shards(tmp_path)


def test_best_move_dataset(tiny_best_move_data):
    _, train_dir, _ = tiny_best_move_data
    path = find_best_move_file(train_dir)
    assert path.name == "behavioral_cloning_data.bag"
    dataset = BestMoveDataset([path])
    assert len(dataset) == len(RECORDS)
    for i, (fen, move, _) in enumerate(RECORDS):
        tokens, move_id = dataset[i]
        assert np.array_equal(tokens, tokenize(fen))
        assert move_id == MOVE_TO_ID[move]
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    dataset.close()
    with pytest.raises(FileNotFoundError):
        find_best_move_file(train_dir / "missing")


def test_best_move_net_output_shape():
    net = BestMoveNet(ModelConfig(dim=8, layers=1, heads=2))
    assert net(torch.zeros(2, 77, dtype=torch.long)).shape == (2, 1968)


def test_parse_args_best_move_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("METIS_DATA_DIR", str(tmp_path))
    _, config, fresh = parse_args(["--task", "best_move", "--checkpoint", str(tmp_path / "ckpt.pt")])
    assert config.task == "best_move"
    assert config.test_file == str(tmp_path / "deepmind/test/behavioral_cloning_data.bag")
    assert not fresh


def test_load_legacy_action_value_checkpoint(tmp_path):
    config = ModelConfig(dim=8, layers=1, heads=2, bins=8)
    path = tmp_path / "legacy.pt"
    torch.save({"config": asdict(config), "state_dict": ActionValueNet(config).state_dict()}, path)
    assert isinstance(load_net(torch.device("cpu"), path), ActionValueNet)


def test_train_dir_setting(monkeypatch, tmp_path):
    monkeypatch.delenv("METIS_TRAIN_DIR", raising=False)
    assert settings.train_dir() == settings.REPO_ROOT.parent / "chess-data/deepmind/train"
    monkeypatch.setenv("METIS_TRAIN_DIR", str(tmp_path))
    assert settings.train_dir() == tmp_path
    assert TrainConfig().train_dir == str(tmp_path)


def test_checkpoint_resume_and_uci(tiny_data, monkeypatch):
    tmp_path, train_dir, test_file = tiny_data
    model_config = ModelConfig(dim=8, layers=1, heads=2, bins=8)
    config = tiny_config(tmp_path, train_dir, test_file)
    metrics = run_training(model_config, config, torch.device("cpu"))
    assert metrics["step"] == 1
    assert math.isfinite(metrics["eval_loss"])
    assert 0.0 <= metrics["eval_mae"] <= 1.0

    checkpoint_path = tmp_path / "ckpt" / "metis.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["config"] == asdict(model_config)
    assert checkpoint["step"] == 1
    assert checkpoint["samples_seen"] == 2
    assert isinstance(checkpoint["git_commit"], str) and checkpoint["git_commit"]
    assert isinstance(checkpoint["git_dirty"], bool)
    assert checkpoint["settings"]["model"] == asdict(model_config)
    assert checkpoint["settings"]["train"]["batch_size"] == 2
    assert checkpoint["settings"]["train_shards"] == [str(path) for path in find_shards(train_dir)]
    assert checkpoint["settings"]["test_file"] == str(test_file)
    assert "optimizer_state_dict" in checkpoint

    resumed_config = tiny_config(tmp_path, train_dir, test_file, steps=2)
    resumed = run_training(model_config, resumed_config, torch.device("cpu"))
    assert resumed["step"] == 2
    resumed_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert resumed_checkpoint["step"] == 2
    assert resumed_checkpoint["samples_seen"] == 4

    with pytest.raises(ValueError, match="--fresh"):
        other_model = ModelConfig(dim=16, layers=1, heads=2, bins=8)
        run_training(other_model, config, torch.device("cpu"))

    load_net(torch.device("cpu"), checkpoint_path)
    monkeypatch.setenv("METIS_CHECKPOINT", str(checkpoint_path))
    stdout = io.StringIO()
    uci_main(io.StringIO("uci\nisready\nposition startpos\ngo\nquit\n"), stdout)
    bestmove = next(line.split()[1] for line in stdout.getvalue().splitlines() if line.startswith("bestmove "))
    assert chess.Move.from_uci(bestmove) in chess.Board().legal_moves


def test_best_move_training_and_uci(tiny_best_move_data, monkeypatch):
    tmp_path, train_dir, test_file = tiny_best_move_data
    model_config = ModelConfig(dim=8, layers=1, heads=2, bins=8)
    config = tiny_config(tmp_path, train_dir, test_file, task="best_move")
    metrics = run_training(model_config, config, torch.device("cpu"))
    assert metrics["step"] == 1
    assert math.isfinite(metrics["eval_loss"])
    assert 0.0 <= metrics["eval_accuracy"] <= 1.0

    checkpoint_path = tmp_path / "ckpt" / "metis.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["arch"] == "best_move"
    assert checkpoint["settings"]["train"]["task"] == "best_move"
    assert checkpoint["settings"]["train_shards"] == [str(find_best_move_file(train_dir))]

    resumed = run_training(
        model_config,
        tiny_config(tmp_path, train_dir, test_file, task="best_move", steps=2),
        torch.device("cpu"),
    )
    assert resumed["step"] == 2

    assert isinstance(load_net(torch.device("cpu"), checkpoint_path), BestMoveNet)
    monkeypatch.setenv("METIS_CHECKPOINT", str(checkpoint_path))
    stdout = io.StringIO()
    uci_main(io.StringIO("uci\nisready\nposition startpos\ngo\nquit\n"), stdout)
    bestmove = next(line.split()[1] for line in stdout.getvalue().splitlines() if line.startswith("bestmove "))
    assert chess.Move.from_uci(bestmove) in chess.Board().legal_moves


def test_main_requires_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA"):
        main([])
