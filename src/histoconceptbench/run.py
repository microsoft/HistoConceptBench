# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run the concept benchmark: evaluate one or more concept models on one or more datasets.

For every configured model (a :class:`~.concept_models.ConceptModel` plugin) and every
configured dataset (tissue), this script

  1. loads the dataset's benchmark metadata and its unique benchmark patches,
  2. computes the model's activation scores for all concepts in the concept bank
     and all patches (each unique patch exactly once),
  3. computes the ``(n_target_concept_groups, n_concepts)`` matrix of concept prediction
     scores (AUROCs, see :mod:`.metrics`) and the per-target-concept-group summary metrics, and
  4. writes, to ``{output_dir}/{dataset}/``:
       - ``auroc_matrix_{model}.npz``: ``auroc``, ``is_target``, ``is_plausible``,
         ``target_concept_group_idx``, ``target_concept_group_label``, ``concept_bank``
       - ``summary_auroc_{model}.csv``: one row per target concept group
       - ``embeddings/{model}.npz`` (only if ``save_embeddings=true``):
         ``patch_ids``, ``embeddings``

Finally, ``{output_dir}/summary_overall.csv`` aggregates all ``summary_auroc_*.csv``
files found in ``output_dir`` (including those of earlier runs) per (model, dataset).

Configuration is managed via Hydra; the default config is ``configs/benchmark.yaml`` at
the repository root (run the benchmark from a clone of the repository). Usage:

    python -m histoconceptbench \\
        benchmark_dir=/path/to/benchmark_metadata \\
        patches_dir=/path/to/benchmark_patches \\
        output_dir=/path/to/results \\
        'datasets=[breast]'
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from .concept_models import ConceptModel
from .data import (
    BenchmarkDataset,
    PatchDataset,
    build_concept_to_group_idx,
    load_concept_bank,
    load_concept_groups,
    load_dataset,
)
from .metrics import (
    compute_dataset_auroc_matrix,
    compute_overall_summary,
    compute_summary,
    compute_target_plausible_masks,
    implausible_count_column,
)

logger = logging.getLogger(__name__)

# configs/ at the repository root (src/histoconceptbench/run.py -> <repo>/configs). Given as an
# absolute path: a relative config_path would make Hydra look for a Python package.
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

# Model plugins are user classes that can live in any package, so their _target_ cannot be
# whitelisted up front; explicitly allow all targets (the config is user-provided) where the
# installed Hydra version supports target whitelists (>= 1.4).
_ALLOW_ALL_TARGETS = getattr(hydra.utils, "UNSAFE_ALLOW_ALL_TARGETS", None)
_INSTANTIATE_KWARGS = {} if _ALLOW_ALL_TARGETS is None else {"_target_whitelist_": _ALLOW_ALL_TARGETS}


def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a model output to a float32 numpy array."""
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def compute_activations(
    model: ConceptModel,
    dataset: BenchmarkDataset,
    n_concepts: int,
    num_workers: int,
    return_embeddings: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run a concept model over all unique patches of a dataset.

    :param model: A concept model on which :meth:`ConceptModel.setup` was already called.
    :param dataset: The benchmark dataset whose ``patch_paths`` are processed in order.
    :param n_concepts: Size of the concept bank (expected number of activation columns).
    :param num_workers: DataLoader worker processes for patch loading/preprocessing.
    :param return_embeddings: Whether to request and collect the model's patch embeddings.
    :return: Tuple ``(activations, embeddings)`` aligned with ``dataset.patch_paths``;
        ``embeddings`` is ``None`` unless ``return_embeddings`` is True.
    :raises ValueError: If the model returns outputs of unexpected shape.
    """
    n_patches = len(dataset.patch_paths)
    loader = DataLoader(
        PatchDataset(dataset.patch_paths, model.preprocess),
        batch_size=model.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=model.collate,
    )
    activations = np.empty((n_patches, n_concepts), dtype=np.float32)
    embeddings: list[np.ndarray] = []

    n_batches = len(loader)
    log_every = max(1, n_batches // 10)
    offset = 0
    for i, batch in enumerate(loader, 1):
        n_in = min(model.batch_size, n_patches - offset)
        output = model.compute_activations(batch, return_embeddings=return_embeddings)

        batch_activations = _to_numpy(output.activations)
        if batch_activations.shape != (n_in, n_concepts):
            raise ValueError(
                f"compute_activations returned activations of shape {batch_activations.shape}, "
                f"expected {(n_in, n_concepts)} (batch size x concept bank size)."
            )
        activations[offset : offset + n_in] = batch_activations

        if return_embeddings:
            if output.embeddings is None:
                raise ValueError("save_embeddings=true, but compute_activations returned no embeddings.")
            batch_embeddings = _to_numpy(output.embeddings)
            if batch_embeddings.ndim != 2 or batch_embeddings.shape[0] != n_in:
                raise ValueError(f"Embeddings must have shape ({n_in}, dim), got {batch_embeddings.shape}.")
            embeddings.append(batch_embeddings)

        offset += n_in
        if i % log_every == 0 or i == n_batches:
            logger.info(f"[{dataset.name}] batch {i}/{n_batches} ({offset:,}/{n_patches:,} patches)")

    n_nan_concepts = int(np.isnan(activations).any(axis=0).sum())
    if n_nan_concepts:
        logger.info(f"[{dataset.name}] {n_nan_concepts} / {n_concepts} concepts have NaN activations")
    return activations, (np.concatenate(embeddings) if return_embeddings else None)


def evaluate(
    cfg: DictConfig,
    model_name: str,
    activations: np.ndarray,
    dataset: BenchmarkDataset,
    concept_bank: list[str],
    concept_to_group_idx: dict[str, int],
) -> pd.DataFrame:
    """Compute and save the AUROC matrix and summary metrics of one model on one dataset.

    :return: The per-target-concept-group summary DataFrame.
    """
    samples = dataset.samples
    target_group_ids = sorted(samples["target_concept_group_idx"].unique().tolist())
    first_rows = samples.drop_duplicates("target_concept_group_idx").set_index("target_concept_group_idx")
    target_labels = [str(first_rows.loc[g, "target_concept_group_label"]) for g in target_group_ids]

    auroc_matrix = compute_dataset_auroc_matrix(activations, samples, target_group_ids)
    is_target, is_plausible = compute_target_plausible_masks(
        concept_bank, concept_to_group_idx, target_group_ids, dataset.plausible_groups
    )
    summary = compute_summary(
        auroc_matrix,
        is_target,
        is_plausible,
        target_group_ids,
        target_labels,
        concept_bank,
        samples,
        min_auroc_threshold=cfg.min_auroc_threshold,
        margin_ks=list(cfg.margin_ks),
    )

    out_dir = Path(cfg.output_dir) / dataset.name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"auroc_matrix_{model_name}.npz",
        auroc=auroc_matrix,
        is_target=is_target,
        is_plausible=is_plausible,
        target_concept_group_idx=np.array(target_group_ids, dtype=np.int64),
        target_concept_group_label=np.array(target_labels, dtype=str),
        concept_bank=np.array(concept_bank, dtype=str),
    )
    summary.to_csv(out_dir / f"summary_auroc_{model_name}.csv", index=False)
    implausible_col = implausible_count_column(cfg.min_auroc_threshold)
    logger.info(
        f"[{dataset.name}] {model_name}: mean target_concept_auroc={summary['target_concept_auroc'].mean():.3f}, "
        f"mean {implausible_col}={summary[implausible_col].mean():.1f}; saved to {out_dir}"
    )
    return summary


def write_overall_summary(output_dir: Path) -> None:
    """Aggregate all ``{output_dir}/{dataset}/summary_auroc_{model}.csv`` files into ``summary_overall.csv``."""
    summaries = {
        (path.stem.removeprefix("summary_auroc_"), path.parent.name): pd.read_csv(path)
        for path in sorted(output_dir.glob("*/summary_auroc_*.csv"))
    }
    if not summaries:
        return
    overall_path = output_dir / "summary_overall.csv"
    compute_overall_summary(summaries).to_csv(overall_path, index=False)
    logger.info(f"Saved overall summary ({len(summaries)} model/dataset combinations) to {overall_path}")


def _resolve_device(device: str) -> str:
    """Resolve ``"auto"`` to ``"cuda"`` if available, else ``"cpu"``."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="benchmark")
def main(cfg: DictConfig) -> None:
    """Evaluate all configured models on all configured datasets."""
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")
    benchmark_dir = Path(cfg.benchmark_dir)
    patches_dir = Path(cfg.patches_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg.device)

    concept_bank = load_concept_bank(benchmark_dir / cfg.concept_bank_file)
    concept_to_group_idx = build_concept_to_group_idx(load_concept_groups(benchmark_dir / "concept_groups.json"))
    n_unmapped = sum(c not in concept_to_group_idx for c in concept_bank)
    if n_unmapped:
        logger.warning(f"{n_unmapped} concept bank entries belong to no concept group (treated as implausible).")
    logger.info(f"Concept bank: {len(concept_bank)} concepts; device: {device}")

    datasets = [load_dataset(benchmark_dir, patches_dir, name) for name in cfg.datasets]

    for model_name, model_cfg in cfg.models.items():
        logger.info(f"{'=' * 60}\nModel: {model_name}\n{'=' * 60}")
        model = hydra.utils.instantiate(model_cfg, **_INSTANTIATE_KWARGS)
        if not isinstance(model, ConceptModel):
            raise TypeError(f"Model '{model_name}' must be a ConceptModel, got {type(model).__name__}.")
        model.setup(concept_bank, device)

        for dataset in datasets:
            activations, embeddings = compute_activations(
                model, dataset, len(concept_bank), cfg.num_workers, return_embeddings=cfg.save_embeddings
            )
            evaluate(cfg, model_name, activations, dataset, concept_bank, concept_to_group_idx)
            if embeddings is not None:
                embeddings_dir = output_dir / dataset.name / "embeddings"
                embeddings_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    embeddings_dir / f"{model_name}.npz",
                    patch_ids=np.array(dataset.patch_ids, dtype=str),
                    embeddings=embeddings,
                )
                logger.info(f"[{dataset.name}] saved {embeddings.shape} embeddings to {embeddings_dir}")
            write_overall_summary(output_dir)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"All results saved to {output_dir}")


if __name__ == "__main__":
    main()
