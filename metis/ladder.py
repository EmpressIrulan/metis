"""Play kept checkpoints in a cutechess-cli ladder and write the rating table."""

import argparse
import math
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import chess.pgn
import numpy as np

from metis import settings

LN10 = math.log(10)
ELO_SCALE = 400.0
Z95 = 1.96
DEFAULT_STOCKFISH_LEVELS = (1320, 1600, 1900, 2200)


@dataclass(frozen=True)
class LadderConfig:
    games: int = 20
    time_control: str = "10+0.1"
    concurrency: int = 1
    max_moves: int = 200
    seed: int = 0
    stockfish_levels: tuple[int, ...] = DEFAULT_STOCKFISH_LEVELS
    checkpoint_dir: Path = field(default_factory=settings.checkpoint_dir)
    output: Path = field(default_factory=lambda: settings.REPO_ROOT / "RATINGS.md")
    cutechess_cli: Path = field(default_factory=settings.cutechess_cli)
    stockfish: Path = field(default_factory=settings.stockfish_path)
    launcher: Path = field(default_factory=lambda: settings.REPO_ROOT / "metis-uci")
    openings: Path = field(default_factory=lambda: settings.REPO_ROOT / "metis" / "openings.epd")


@dataclass(frozen=True)
class Version:
    name: str
    checkpoint: Path


@dataclass(frozen=True)
class Engine:
    name: str
    cmd: Path
    args: tuple[str, ...] = ()
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Match:
    a: str
    b: str
    a_wins: int
    draws: int
    b_wins: int

    @property
    def games(self) -> int:
        return self.a_wins + self.draws + self.b_wins


@dataclass
class RatingEstimate:
    names: tuple[str, ...]
    elo: dict[str, float]
    stderr: dict[str, float]
    covariance: np.ndarray

    def difference(self, a: str, b: str) -> tuple[float, float]:
        """Return the Elo difference a - b and its standard error."""
        ia = self.names.index(a)
        ib = self.names.index(b)
        variance = self.covariance[ia, ia] + self.covariance[ib, ib] - 2 * self.covariance[ia, ib]
        return self.elo[a] - self.elo[b], math.sqrt(max(variance, 0.0))


def version_key(name: str) -> str:
    return f"version:{name}"


def stockfish_key(level: int) -> str:
    return f"stockfish:{level}"


def find_checkpoints(directory: str | Path) -> list[Path]:
    """All kept .pt checkpoints in directory, oldest first."""
    checkpoints = [path for path in Path(directory).glob("*.pt") if path.is_file()]
    if not checkpoints:
        raise FileNotFoundError(f"no .pt checkpoints found in {directory}")
    checkpoints.sort(key=lambda path: (path.stat().st_mtime_ns, path.name))
    names = [path.stem for path in checkpoints]
    if len(names) != len(set(names)):
        raise ValueError(f"checkpoint filenames in {directory} must have unique stems")
    return checkpoints


def build_cutechess_command(
    config: LadderConfig,
    engine_a: Engine,
    engine_b: Engine,
    pgnout: Path,
) -> list[str]:
    command = [str(config.cutechess_cli)]
    for engine in (engine_a, engine_b):
        command += ["-engine", f"name={engine.name}", f"cmd={engine.cmd}", "proto=uci"]
        for arg in engine.args:
            command.append(f"arg={arg}")
        for option in engine.options:
            command.append(f"option.{option}")
    command += [
        "-each",
        f"tc={config.time_control}",
        "-games",
        str(config.games),
        "-repeat",
        "2",
        "-openings",
        f"file={config.openings}",
        "format=epd",
        "order=random",
        "-srand",
        str(config.seed),
        "-maxmoves",
        str(config.max_moves),
        "-concurrency",
        str(config.concurrency),
        "-pgnout",
        str(pgnout),
        "min",
    ]
    return command


def parse_pgn_results(pgn_path: Path, engine_a: str, engine_b: str) -> tuple[int, int, int]:
    """Return (a wins, draws, b wins) from a two-engine PGN file."""
    if not pgn_path.exists():
        raise RuntimeError(f"cutechess-cli wrote no PGN to {pgn_path}")
    a_wins = draws = b_wins = 0
    with pgn_path.open(encoding="utf-8") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            white = game.headers.get("White")
            black = game.headers.get("Black")
            result = game.headers.get("Result")
            if {white, black} != {engine_a, engine_b}:
                raise RuntimeError(f"unexpected players {white!r} vs {black!r} in {pgn_path}")
            a_is_white = white == engine_a
            if result == "1/2-1/2":
                draws += 1
            elif result == "1-0":
                if a_is_white:
                    a_wins += 1
                else:
                    b_wins += 1
            elif result == "0-1":
                if a_is_white:
                    b_wins += 1
                else:
                    a_wins += 1
            else:
                raise RuntimeError(f"unfinished or unknown result {result!r} in {pgn_path}")
    return a_wins, draws, b_wins


def run_match(engine_a: Engine, engine_b: Engine, config: LadderConfig) -> tuple[int, int, int]:
    """Run one two-engine cutechess-cli encounter and return a's W/D/L."""
    with tempfile.TemporaryDirectory(prefix="metis-ladder-") as tmp:
        pgnout = Path(tmp) / "games.pgn"
        command = build_cutechess_command(config, engine_a, engine_b, pgnout)
        completed = subprocess.run(
            command,
            cwd=settings.REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            output = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"cutechess-cli exited with {completed.returncode} for "
                f"{engine_a.name} vs {engine_b.name}: {output[-1000:]}"
            )
        outcome = parse_pgn_results(pgnout, engine_a.name, engine_b.name)
    if sum(outcome) != config.games:
        raise RuntimeError(
            f"cutechess-cli finished {sum(outcome)} games for "
            f"{engine_a.name} vs {engine_b.name}, expected {config.games}"
        )
    return outcome


def _expected_score(rating_a: float, rating_b: float) -> float:
    x = (rating_a - rating_b) * LN10 / ELO_SCALE
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def fit_ratings(
    matches: Sequence[Match],
    free_players: Sequence[str],
    fixed_ratings: dict[str, float],
) -> RatingEstimate:
    """Fit Elo ratings by maximum likelihood with fixed opponents as anchors."""
    names = tuple(free_players)
    if len(names) != len(set(names)):
        raise ValueError("free player names must be unique")
    free_index = {name: i for i, name in enumerate(names)}
    known = set(free_index) | set(fixed_ratings)
    for match in matches:
        unknown = {match.a, match.b} - known
        if unknown:
            raise ValueError(f"match refers to unknown players {sorted(unknown)}")

    graph: dict[str, set[str]] = defaultdict(set)
    for match in matches:
        if match.games:
            graph[match.a].add(match.b)
            graph[match.b].add(match.a)
    for name in names:
        seen = {name}
        stack = [name]
        anchored = False
        while stack and not anchored:
            player = stack.pop()
            if player in fixed_ratings:
                anchored = True
                break
            for opponent in graph[player]:
                if opponent not in seen:
                    seen.add(opponent)
                    stack.append(opponent)
        if not anchored:
            raise ValueError(f"rating for {name} has no path to a fixed anchor")

    result: tuple[float, np.ndarray, np.ndarray] | None = None

    def objective(rating_values: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        gradient = np.zeros(len(names))
        hessian = np.zeros((len(names), len(names)))
        log_likelihood = 0.0
        for match in matches:
            games = match.games
            if not games:
                continue
            rating_a = (
                rating_values[free_index[match.a]]
                if match.a in free_index
                else fixed_ratings[match.a]
            )
            rating_b = (
                rating_values[free_index[match.b]]
                if match.b in free_index
                else fixed_ratings[match.b]
            )
            p = min(max(_expected_score(rating_a, rating_b), 1e-12), 1.0 - 1e-12)
            score = match.a_wins + 0.5 * match.draws
            log_likelihood += score * math.log(p) + (games - score) * math.log(1.0 - p)
            gradient_term = LN10 / ELO_SCALE * (score - games * p)
            if match.a in free_index:
                ia = free_index[match.a]
                gradient[ia] += gradient_term
            if match.b in free_index:
                ib = free_index[match.b]
                gradient[ib] -= gradient_term
            weight = (LN10 / ELO_SCALE) ** 2 * games * p * (1.0 - p)
            if match.a in free_index:
                ia = free_index[match.a]
                hessian[ia, ia] -= weight
                if match.b in free_index:
                    hessian[ia, free_index[match.b]] += weight
            if match.b in free_index:
                ib = free_index[match.b]
                hessian[ib, ib] -= weight
                if match.a in free_index:
                    hessian[ib, free_index[match.a]] += weight
        return log_likelihood, gradient, hessian

    if names:
        start = float(np.mean(list(fixed_ratings.values()))) if fixed_ratings else 0.0
        ratings = np.full(len(names), start)
        for _ in range(100):
            log_likelihood, gradient, hessian = objective(ratings)
            if np.max(np.abs(gradient)) < 1e-7:
                break
            try:
                step = np.linalg.solve(-hessian, gradient)
            except np.linalg.LinAlgError:
                raise ValueError("could not solve for ratings; the ladder is not connected") from None
            largest = float(np.max(np.abs(step)))
            if largest > 400.0:
                step *= 400.0 / largest
            for _ in range(30):
                candidate = ratings + step
                candidate_ll, _, _ = objective(candidate)
                if candidate_ll >= log_likelihood - 1e-9:
                    ratings = candidate
                    break
                step *= 0.5
            else:
                break
        result = objective(ratings)
        information = -result[2]
        try:
            covariance = np.linalg.inv(information)
        except np.linalg.LinAlgError:
            raise ValueError("could not estimate rating errors; the ladder is not connected") from None
        stderr_values = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    else:
        result = objective(np.zeros(0))
        covariance = np.zeros((0, 0))
        stderr_values = np.zeros(0)

    elo = {name: float(ratings[i]) if names else 0.0 for i, name in enumerate(names)}
    stderr = {name: float(stderr_values[i]) for i, name in enumerate(names)}
    return RatingEstimate(names, elo, stderr, covariance)


def _escape_markdown(text: str) -> str:
    return text.replace("|", "\\|")


def render_table(
    versions: Sequence[Version],
    matches: Sequence[Match],
    ratings: RatingEstimate,
) -> str:
    games_by_player = {version_key(version.name): 0 for version in versions}
    for match in matches:
        if match.a in games_by_player:
            games_by_player[match.a] += match.games
        if match.b in games_by_player:
            games_by_player[match.b] += match.games

    lines = [
        "# Ratings",
        "",
        "| Version | Games | Elo (95% CI) | Change (95% CI) |",
        "| --- | ---: | ---: | ---: |",
    ]
    previous_key = None
    for version in versions:
        key = version_key(version.name)
        elo = ratings.elo[key]
        interval = Z95 * ratings.stderr[key]
        if previous_key is None:
            change = "—"
        else:
            delta, stderr = ratings.difference(key, previous_key)
            change = f"{delta:+.0f} ± {Z95 * stderr:.0f}"
        lines.append(
            f"| {_escape_markdown(version.name)} | {games_by_player[key]} | "
            f"{elo:.0f} ± {interval:.0f} | {change} |"
        )
        previous_key = key
    return "\n".join(lines) + "\n"


def run_ladder(config: LadderConfig, log: Callable[[str], None] = print) -> RatingEstimate:
    if config.games < 1 or config.games % 2:
        raise ValueError("games must be a positive even number")
    if config.concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if config.max_moves < 0:
        raise ValueError("max_moves must not be negative")
    if not config.stockfish_levels:
        raise ValueError("at least one Stockfish level is needed")

    versions = [Version(path.stem, path) for path in find_checkpoints(config.checkpoint_dir)]
    matches: list[Match] = []
    for i, version in enumerate(versions):
        engine = Engine(
            name=f"metis-{i}",
            cmd=config.launcher,
            args=(str(version.checkpoint.resolve()),),
        )
        for j, older in enumerate(versions[:i]):
            opponent = Engine(
                name=f"metis-{j}",
                cmd=config.launcher,
                args=(str(older.checkpoint.resolve()),),
            )
            outcome = run_match(engine, opponent, config)
            matches.append(
                Match(version_key(version.name), version_key(older.name), *outcome)
            )
            log(
                f"{version.name} vs {older.name}: "
                f"+{outcome[0]} ={outcome[1]} -{outcome[2]}"
            )
        for level in config.stockfish_levels:
            opponent = Engine(
                name=f"stockfish-{level}",
                cmd=config.stockfish,
                options=("UCI_LimitStrength=true", f"UCI_Elo={level}"),
            )
            outcome = run_match(engine, opponent, config)
            matches.append(
                Match(version_key(version.name), stockfish_key(level), *outcome)
            )
            log(
                f"{version.name} vs Stockfish {level}: "
                f"+{outcome[0]} ={outcome[1]} -{outcome[2]}"
            )

    fixed = {stockfish_key(level): float(level) for level in config.stockfish_levels}
    ratings = fit_ratings(
        matches,
        [version_key(version.name) for version in versions],
        fixed,
    )
    table = render_table(versions, matches, ratings)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(table, encoding="utf-8")
    return ratings


def _parse_levels(text: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("stockfish levels must be comma-separated integers") from None
    if not levels:
        raise argparse.ArgumentTypeError("at least one Stockfish level is needed")
    if len(levels) != len(set(levels)):
        raise argparse.ArgumentTypeError("Stockfish levels must be unique")
    return levels


def parse_args(argv=None) -> LadderConfig:
    defaults = LadderConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=defaults.games)
    parser.add_argument("--tc", dest="time_control", default=defaults.time_control)
    parser.add_argument("--concurrency", type=int, default=defaults.concurrency)
    parser.add_argument("--max-moves", type=int, default=defaults.max_moves)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--stockfish-levels",
        type=_parse_levels,
        default=",".join(str(level) for level in defaults.stockfish_levels),
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.checkpoint_dir)
    parser.add_argument("--output", type=Path, default=defaults.output)
    parser.add_argument("--cutechess-cli", type=Path, default=defaults.cutechess_cli)
    parser.add_argument("--stockfish", type=Path, default=defaults.stockfish)
    parser.add_argument("--launcher", type=Path, default=defaults.launcher)
    parser.add_argument("--openings", type=Path, default=defaults.openings)
    args = parser.parse_args(argv)
    return LadderConfig(
        games=args.games,
        time_control=args.time_control,
        concurrency=args.concurrency,
        max_moves=args.max_moves,
        seed=args.seed,
        stockfish_levels=args.stockfish_levels,
        checkpoint_dir=args.checkpoint_dir,
        output=args.output,
        cutechess_cli=args.cutechess_cli,
        stockfish=args.stockfish,
        launcher=args.launcher,
        openings=args.openings,
    )


def main(argv=None) -> None:
    config = parse_args(argv)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    run_ladder(config)
    print(f"wrote {config.output}")


if __name__ == "__main__":
    main()
