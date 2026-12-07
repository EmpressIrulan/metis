# metis

A chess move model trained on Stockfish-labelled positions, sized to train on one RTX 3060.

Training data lives outside the repo in `~/chess-data` (DeepMind ChessBench best-move set, Lichess puzzles, Lichess October 2026 games). Research notes are in brain3 under `chess-move-model-research-2026-12-01`.

## Licences

- Code: [GNU Affero General Public License v3.0 only (AGPL-3.0-only)](LICENSE).
- Metis model weights: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](LICENSE-WEIGHTS).

## Training data attribution

- [ChessBench](https://github.com/google-deepmind/searchless_chess#license-and-disclaimer) best-move training set, from *[Amortized Planning with Large-Scale Transformers: A Case Study on Chess](https://arxiv.org/abs/2402.04494)*. Copyright 2024 DeepMind Technologies Limited. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), except for portions sourced from Lichess under CC0.
- [Lichess Open Database](https://database.lichess.org/) puzzles and October 2026 games are released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
