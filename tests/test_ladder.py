import math
import os

import pytest

from metis import ladder, settings
from metis.ladder import (
    Engine,
    LadderConfig,
    Match,
    Version,
    build_cutechess_command,
    fit_ratings,
    parse_args,
    parse_pgn_results,
    render_table,
    run_ladder,
    version_key,
)


def write_pgn(path, games):
    with path.open("w", encoding="utf-8") as handle:
        for white, black, result in games:
            handle.write(f'[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n\n')
            handle.write(f"1. e4 {result}\n\n")
    return path


def test_find_checkpoints_orders_by_age(tmp_path):
    old = tmp_path / "old.pt"
    new = tmp_path / "new.pt"
    old.write_bytes(b"")
    new.write_bytes(b"")
    old.touch()
    os.utime(old, ns=(1_000_000_000, 1_000_000_000))
    os.utime(new, ns=(2_000_000_000, 2_000_000_000))
    assert ladder.find_checkpoints(tmp_path) == [old, new]
    with pytest.raises(FileNotFoundError):
        ladder.find_checkpoints(tmp_path / "missing")


def test_build_cutechess_command(tmp_path):
    config = LadderConfig(
        games=20,
        time_control="5+0.05",
        concurrency=2,
        max_moves=120,
        seed=7,
        stockfish_levels=(1600,),
        cutechess_cli=tmp_path / "cutechess-cli",
        stockfish=tmp_path / "stockfish",
        launcher=tmp_path / "metis-uci",
        openings=tmp_path / "openings.epd",
    )
    version_engine = Engine("metis-0", config.launcher, args=(str(tmp_path / "v0.pt"),))
    stockfish_engine = Engine(
        "stockfish-1600",
        config.stockfish,
        options=("UCI_LimitStrength=true", "UCI_Elo=1600"),
    )
    command = build_cutechess_command(config, version_engine, stockfish_engine, tmp_path / "games.pgn")
    assert command[0] == str(config.cutechess_cli)
    assert f"arg={tmp_path / 'v0.pt'}" in command
    assert "option.UCI_LimitStrength=true" in command
    assert "option.UCI_Elo=1600" in command
    assert command.count("-engine") == 2
    assert command[command.index("-games") + 1] == "20"
    assert command[command.index("-repeat") + 1] == "2"
    assert command[command.index("-openings") + 1] == f"file={config.openings}"
    assert command[-3:] == ["-pgnout", str(tmp_path / "games.pgn"), "min"]


def test_parse_pgn_results_tracks_colors(tmp_path):
    pgn = write_pgn(
        tmp_path / "games.pgn",
        [
            ("metis-0", "metis-1", "1-0"),
            ("metis-1", "metis-0", "1-0"),
            ("metis-0", "metis-1", "1/2-1/2"),
            ("metis-1", "metis-0", "0-1"),
        ],
    )
    assert parse_pgn_results(pgn, "metis-0", "metis-1") == (2, 1, 1)
    with pytest.raises(RuntimeError, match="unexpected players"):
        parse_pgn_results(pgn, "metis-0", "other")


def test_fit_ratings_recovers_elo_and_error():
    matches = [Match("a", "anchor", 60, 30, 10)]
    estimate = fit_ratings(matches, ["a"], {"anchor": 1500.0})
    expected_elo = 1500.0 + 400.0 * math.log10(0.75 / 0.25)
    expected_error = 400.0 / math.log(10) / math.sqrt(100 * 0.75 * 0.25)
    assert estimate.elo["a"] == pytest.approx(expected_elo, abs=1e-3)
    assert estimate.stderr["a"] == pytest.approx(expected_error, rel=1e-3)
    difference, error = estimate.difference("a", "a")
    assert difference == 0.0
    assert error == 0.0


def test_fit_ratings_difference_error_uses_covariance():
    matches = [
        Match("v1", "anchor", 50, 0, 50),
        Match("v2", "anchor", 75, 0, 25),
    ]
    estimate = fit_ratings(matches, ["v1", "v2"], {"anchor": 1500.0})
    assert estimate.elo["v1"] == pytest.approx(1500.0, abs=1e-3)
    assert estimate.elo["v2"] == pytest.approx(1500.0 + 400.0 * math.log10(3.0), abs=1e-3)
    difference, error = estimate.difference("v2", "v1")
    assert difference == pytest.approx(400.0 * math.log10(3.0), abs=1e-3)
    assert error == pytest.approx(math.hypot(estimate.stderr["v1"], estimate.stderr["v2"]))


def test_fit_ratings_requires_anchors():
    with pytest.raises(ValueError, match="fixed anchor"):
        fit_ratings([Match("a", "b", 1, 0, 0)], ["a", "b"], {})


def test_run_ladder_writes_table(monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for name in ("v0", "v1"):
        (checkpoint_dir / f"{name}.pt").write_bytes(b"")
    output = tmp_path / "RATINGS.md"
    config = LadderConfig(
        games=4,
        stockfish_levels=(1600,),
        checkpoint_dir=checkpoint_dir,
        output=output,
    )
    calls = []

    def fake_run_match(engine_a, engine_b, config):
        calls.append((engine_a.name, engine_b.name))
        return 3, 0, 1

    monkeypatch.setattr(ladder, "run_match", fake_run_match)
    estimate = run_ladder(config, log=lambda _: None)
    assert set(estimate.elo) == {version_key("v0"), version_key("v1")}
    assert len(calls) == 3
    text = output.read_text(encoding="utf-8")
    assert "| v0 | 8 |" in text
    assert "| v1 | 8 |" in text
    assert "| — |" in text


def test_render_table_formats_delta(tmp_path):
    versions = [Version("v0", tmp_path / "v0.pt"), Version("v1", tmp_path / "v1.pt")]
    matches = [
        Match(version_key("v0"), "stockfish:1600", 50, 0, 50),
        Match(version_key("v1"), "stockfish:1600", 75, 0, 25),
    ]
    estimate = fit_ratings(matches, [version_key("v0"), version_key("v1")], {"stockfish:1600": 1600.0})
    table = render_table(versions, matches, estimate)
    assert "| Version | Games | Elo (95% CI) | Change (95% CI) |" in table
    assert "| v0 | 100 | 1600 ±" in table
    assert "| v1 | 100 | 1791 ±" in table
    assert "+191 ±" in table


def test_parse_args_stockfish_levels(tmp_path):
    config = parse_args(
        [
            "--games",
            "10",
            "--stockfish-levels",
            "1500,2000",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
            "--output",
            str(tmp_path / "RATINGS.md"),
        ]
    )
    assert config.games == 10
    assert config.stockfish_levels == (1500, 2000)
    assert config.checkpoint_dir == tmp_path / "checkpoints"
    assert config.output == tmp_path / "RATINGS.md"
    with pytest.raises(SystemExit):
        parse_args(["--stockfish-levels", "1500,1500"])


def test_run_ladder_rejects_odd_games(tmp_path):
    config = LadderConfig(games=3, checkpoint_dir=tmp_path, output=tmp_path / "RATINGS.md")
    with pytest.raises(ValueError, match="even"):
        run_ladder(config, log=lambda _: None)


def test_tools_settings(monkeypatch, tmp_path):
    monkeypatch.delenv("METIS_TOOLS_DIR", raising=False)
    monkeypatch.delenv("METIS_CUTECHESS_CLI", raising=False)
    monkeypatch.delenv("METIS_STOCKFISH", raising=False)
    tools = settings.REPO_ROOT.parent / "tools"
    assert settings.tools_dir() == tools
    assert settings.cutechess_cli() == tools / "cutechess-cli"
    assert settings.stockfish_path() == tools / "stockfish"
    monkeypatch.setenv("METIS_TOOLS_DIR", str(tmp_path))
    assert settings.cutechess_cli() == tmp_path / "cutechess-cli"
    assert settings.stockfish_path() == tmp_path / "stockfish"
    monkeypatch.setenv("METIS_CUTECHESS_CLI", str(tmp_path / "custom-cli"))
    monkeypatch.setenv("METIS_STOCKFISH", str(tmp_path / "sf"))
    assert settings.cutechess_cli() == tmp_path / "custom-cli"
    assert settings.stockfish_path() == tmp_path / "sf"
