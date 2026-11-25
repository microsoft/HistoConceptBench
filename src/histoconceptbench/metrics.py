# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Concept prediction scores (AUROC matrix) and per-target-concept summary metrics.

For every target concept group of a dataset, every concept in the concept bank gets a
concept prediction score: the AUROC of its activation scores in separating the target's
positive from its negative samples. Each concept is then categorised relative to the target as:

  - "target" (a correct concept): it belongs to the target's own concept group,
  - "plausible": its concept group is expected to almost always co-occur with the target's
    group due to a biological connection, as listed in ``related_concepts_{dataset}.json``,
  - "implausible": neither of the above.

``NaN`` activation scores are supported: a concept with any ``NaN`` activation score among a
target's patches gets a ``NaN`` AUROC for that target, and ``NaN`` AUROCs are ignored
by all summary metrics (i.e. such concepts count as "not predicted").
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def compute_auroc_matrix(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute the AUROC of every column of ``scores`` for a shared binary label, vectorized.

    Uses the Mann-Whitney U / rank-sum formulation (ties get average ranks), which is
    equivalent to ``sklearn.metrics.roc_auc_score(labels, scores[:, j])`` per column.

    :param scores: Float array of shape ``(n_samples, n_concepts)``.
    :param labels: Boolean array of shape ``(n_samples,)``.
    :return: Array of shape ``(n_concepts,)``; ``NaN`` for columns containing ``NaN``,
        and all-``NaN`` if ``labels`` contains only one class.
    """
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1], np.nan)
    nan_columns = np.isnan(scores).any(axis=0)
    ranks = rankdata(np.where(np.isnan(scores), 0.0, scores), axis=0, method="average")
    auroc = (ranks[labels].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auroc[nan_columns] = np.nan
    return auroc


def compute_dataset_auroc_matrix(
    activations: np.ndarray,
    samples: pd.DataFrame,
    target_group_ids: Sequence[int],
) -> np.ndarray:
    """Compute the ``(n_target_concept_groups, n_concepts)`` AUROC matrix of one dataset.

    :param activations: Concept activations of the unique patches, shape ``(n_patches, n_concepts)``.
    :param samples: Benchmark rows with ``target_concept_group_idx``, ``positive_sample``,
        and ``patch_idx`` (row index into ``activations``).
    :param target_group_ids: Ordered target ``concept_group_idx`` values (matrix rows).
    :return: AUROC matrix, computed per target over that target's own positive/negative patches.
    """
    target_col = samples["target_concept_group_idx"].to_numpy()
    positive_col = samples["positive_sample"].to_numpy(dtype=bool)
    patch_idx_col = samples["patch_idx"].to_numpy()

    auroc_matrix = np.full((len(target_group_ids), activations.shape[1]), np.nan)
    for gi, g in enumerate(target_group_ids):
        mask = target_col == g
        auroc_matrix[gi] = compute_auroc_matrix(activations[patch_idx_col[mask]], positive_col[mask])
    return auroc_matrix


def compute_target_plausible_masks(
    concept_bank: Sequence[str],
    concept_to_group_idx: dict[str, int],
    target_group_ids: Sequence[int],
    plausible_groups: dict[int, set[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build boolean ``(n_target_concept_groups, n_concepts)`` "target" and "plausible" masks.

    :param concept_bank: Concept strings (matrix columns).
    :param concept_to_group_idx: Concept -> ``concept_group_idx``. Concepts without a
        group are marked False in both masks (i.e. treated as implausible).
    :param target_group_ids: Ordered target ``concept_group_idx`` values (matrix rows).
    :param plausible_groups: Symmetric ``concept_group_idx`` adjacency of plausible groups.
    :return: Tuple ``(is_target, is_plausible)``.
    """
    concept_group_idx = np.array([concept_to_group_idx.get(c, -1) for c in concept_bank])
    is_target = np.zeros((len(target_group_ids), len(concept_bank)), dtype=bool)
    is_plausible = np.zeros_like(is_target)
    for gi, g in enumerate(target_group_ids):
        is_target[gi] = concept_group_idx == g
        plausible = plausible_groups.get(g)
        if plausible:
            is_plausible[gi] = np.isin(concept_group_idx, list(plausible))
    return is_target, is_plausible


def implausible_count_column(min_auroc_threshold: float) -> str:
    """Name of the implausible-concept count column, e.g. 0.65 -> "num_implausible_concepts_65".

    The threshold is given in percent; non-integer percentages use "p" as decimal point
    (e.g. 0.655 -> "num_implausible_concepts_65p5").
    """
    return f"num_implausible_concepts_{min_auroc_threshold * 100:g}".replace(".", "p")


def compute_summary(
    auroc_matrix: np.ndarray,
    is_target: np.ndarray,
    is_plausible: np.ndarray,
    target_group_ids: Sequence[int],
    target_labels: Sequence[str],
    concept_bank: Sequence[str],
    samples: pd.DataFrame,
    min_auroc_threshold: float,
    margin_ks: Sequence[int],
) -> pd.DataFrame:
    """Derive per-target-concept-group summary metrics from the AUROC matrix.

    :param auroc_matrix: ``(n_target_concept_groups, n_concepts)`` AUROC values.
    :param is_target: Mask of target-group concepts (see :func:`compute_target_plausible_masks`).
    :param is_plausible: Mask of plausible-group concepts.
    :param target_group_ids: Ordered target ``concept_group_idx`` values.
    :param target_labels: ``target_concept_group_label`` per target, aligned with ``target_group_ids``.
    :param concept_bank: Concept strings (matrix columns).
    :param samples: Benchmark rows, used for the per-target sample counts.
    :param min_auroc_threshold: AUROC above which a concept counts as "predicted".
    :param margin_ks: ``k`` values for the ``margin_at_{k}`` columns.
    :return: One row per target concept group with columns:

        - ``target_concept_group_idx``, ``target_concept_group_label``
        - ``n_positive_samples``, ``n_negative_samples``: benchmark patches used for the AUROCs
        - ``n_target_concepts``: concepts in the target's concept group
        - ``n_plausible_concepts``: concepts in concept groups that are plausible for the target (ground truth)
        - ``best_target_concept``: target-group concept with the highest AUROC
        - ``target_concept_auroc``: AUROC of ``best_target_concept``
        - ``target_concept_auroc_rank``: rank of ``best_target_concept`` among all scored concepts
        - ``num_implausible_concepts_{threshold}``: implausible concepts with AUROC >
          ``min_auroc_threshold`` (column name from :func:`implausible_count_column`)
        - ``margin_at_{k}``: ``target_concept_auroc`` minus the mean AUROC of the top-``k``
          implausible concepts (fewer than ``k`` are averaged over all available)

        Metrics involving the target concept are ``NaN`` if no target-group concept was scored.
    """
    concept_bank_arr = np.asarray(concept_bank)
    implausible_col = implausible_count_column(min_auroc_threshold)
    counts = samples.groupby("target_concept_group_idx")["positive_sample"].agg(["sum", "size"])

    rows = []
    for gi, (g, label) in enumerate(zip(target_group_ids, target_labels)):
        auroc_row = auroc_matrix[gi]
        scored = ~np.isnan(auroc_row)
        target_mask, plausible_mask = is_target[gi], is_plausible[gi]
        implausible_mask = ~target_mask & ~plausible_mask
        predicted_mask = scored & (np.where(scored, auroc_row, -np.inf) > min_auroc_threshold)

        n_pos = int(counts.loc[g, "sum"]) if g in counts.index else 0
        n_total = int(counts.loc[g, "size"]) if g in counts.index else 0
        row: dict[str, object] = {
            "target_concept_group_idx": g,
            "target_concept_group_label": label,
            "n_positive_samples": n_pos,
            "n_negative_samples": n_total - n_pos,
            "n_target_concepts": int(target_mask.sum()),
            "n_plausible_concepts": int(plausible_mask.sum()),
        }

        if (target_mask & scored).any():
            target_values = np.where(target_mask & scored, auroc_row, -np.inf)
            best_idx = int(np.argmax(target_values))
            best_value = float(auroc_row[best_idx])
            # Rank among scored concepts by descending AUROC (ties: lower index first).
            order = np.argsort(-np.where(scored, auroc_row, -np.inf), kind="stable")
            row["best_target_concept"] = str(concept_bank_arr[best_idx])
            row["target_concept_auroc"] = best_value
            row["target_concept_auroc_rank"] = int(np.where(order == best_idx)[0][0]) + 1
        else:
            best_value = float("nan")
            row["best_target_concept"] = float("nan")
            row["target_concept_auroc"] = float("nan")
            row["target_concept_auroc_rank"] = float("nan")

        row[implausible_col] = int((predicted_mask & implausible_mask).sum())

        implausible_values = np.sort(auroc_row[implausible_mask & scored])[::-1]
        for k in margin_ks:
            row[f"margin_at_{k}"] = (
                float(best_value - implausible_values[:k].mean())
                if not np.isnan(best_value) and len(implausible_values) > 0
                else float("nan")
            )

        rows.append(row)
    return pd.DataFrame(rows)


def compute_overall_summary(summaries: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Aggregate per-target summaries into one row per (model, dataset).

    :param summaries: ``(model, dataset) -> summary`` DataFrames from :func:`compute_summary`.
    :return: DataFrame with ``model``, ``dataset``, ``n_target_concept_groups``,
        ``n_target_concept_groups_scored`` (non-``NaN`` ``target_concept_auroc``), and the
        ``NaN``-ignoring mean and median of every numeric metric column (prefixed ``mean_``
        and ``median_``).
    """
    metric_prefixes = ("target_concept_auroc", "num_implausible_concepts_", "margin_at_")

    def _aggregate(model: str, dataset: str, summary: pd.DataFrame) -> dict[str, object]:
        row: dict[str, object] = {
            "model": model,
            "dataset": dataset,
            "n_target_concept_groups": len(summary),
            "n_target_concept_groups_scored": int(summary["target_concept_auroc"].notna().to_numpy().sum()),
        }
        for col in summary.columns:
            if col.startswith(metric_prefixes):
                values = pd.Series(summary[col], dtype=float)
                row[f"mean_{col}"] = float(values.mean())
                row[f"median_{col}"] = float(values.median())
        return row

    return pd.DataFrame(
        [_aggregate(model, dataset, summary) for (model, dataset), summary in sorted(summaries.items())]
    )
