# Agent rules

Every agent working in this repo follows these rules, including agents run by contributors.

1. Keep changes small, one idea per PR. Every line is read before it is merged.
2. Do not add code that the PR does not explain.
3. Do not hardcode absolute or home-directory paths. Data, checkpoint and tool locations come from settings, which default to paths beside the repo:
   - training data: `../chess-data`
   - checkpoints: `../checkpoints`
   - tools: `../tools`
4. Do not add README sections or docs that were not asked for.

The repo is public. Keep machine names, personal paths and other private details out of files, commits, issues and PRs.
