# Instructions for GitHub Copilot

Based on https://docs.github.com/en/copilot/using-github-copilot/using-copilot-coding-agent-to-work-on-tasks/best-practices-for-using-copilot-to-work-on-tasks

## Project Overview

HistoConceptBench is a benchmark for evaluating
histomorphological concept prediction of pathology models such as vision-language models. It is
maintained by the Biomedical Imaging team at Microsoft Research UK.

The active package lives in `src/histoconceptbench/`:
- `concept_models/` — the model plugin interface, a deterministic dummy model, and
  the PathGen-CLIP-L integration
- `data.py` — benchmark metadata and patch loading
- `extract_patches.py` — TCGA whole-slide patch extraction
- `metrics.py` — AUROC and summary metric computation
- `run.py` — Hydra-driven benchmark execution

The supported configurations are `configs/benchmark.yaml` and
`configs/extract_patches.yaml`.

## General Principles

- Developer tasks are automated via `just`. Read through the `Justfile` and
  familiarise yourself with the available commands before making changes.

## Code Style

- Avoid code duplication; follow the DRY principle.
- Use `pathlib.Path` for all file path handling.
- Write small functions with proper type annotations.
- Follow the existing code style of the project.
- Include the Microsoft copyright and MIT license header at the top of Python source
  files. Preserve third-party license notices and update `NOTICE` when incorporating
  third-party code.
- Before pushing, run `just format` and `just lint` to fix formatting and linting
  errors, then `just types` to check for type errors. Only use
  `# pyright: ignore[<error-category>]` if there is no other resolution.
- Always run `just check` before making a commit.
- Make sure all PRs are small and address one concern at a time.

## Instructions for Specific Tasks

- To upgrade a Python package: `uv lock -P <package-name>`
- When receiving a comment that reflects a general principle for this repo,
  add it to `.github/copilot-instructions.md`.

## Pull Requests

- Make small, focused PRs implementing a single change.
- Include a high-level summary in the PR description (not a file-by-file list).
- Link to relevant issues where applicable.

## Environment and Package Management

- The environment is managed by uv. Re-create it with `just env`.
- Run the benchmark with `uv run python -m histoconceptbench` and patch extraction
  with `uv run python -m histoconceptbench.extract_patches`.
- Do not install packages manually; update `pyproject.toml` and re-run `uv sync`.
