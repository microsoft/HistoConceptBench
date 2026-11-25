# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Loading of the published benchmark metadata and the extracted benchmark patches.

Expected layout (metadata as published with the benchmark; patches as written by the
benchmark's patch extraction entry point, ``python -m histoconceptbench.extract_patches``):

    {benchmark_dir}/
        benchmark_samples_{dataset}.csv
        related_concepts_{dataset}.json
        concept_groups.json
        concept_bank_quilt1m_filtered_989.json
    {patches_dir}/
        {dataset}/{wsi_id}_{x}_{y}.png
"""

from __future__ import annotations

import ast
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
from PIL import Image, PngImagePlugin
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Patches extracted with OpenSlide may embed the slide's ICC color profile (up to ~1.7 MB
# for some Aperio scanners), which exceeds Pillow's default 1 MB limit for PNG metadata
# chunks. The profile is metadata only (pixel values are the raw slide RGB values and are
# used as-is), so allow larger chunks instead of failing to open these patches.
PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, 16 * 1024**2)

DATASETS = ("breast", "lung", "brain", "renal")


def patch_path(dataset: str, wsi_id: str, x: int, y: int) -> Path:
    """Path of a benchmark patch relative to the patches folder: ``{dataset}/{wsi_id}_{x}_{y}.png``."""
    return Path(dataset) / f"{wsi_id}_{x}_{y}.png"


@dataclass
class BenchmarkDataset:
    """Metadata and patches of one benchmark dataset (tissue).

    :param name: Dataset name, e.g. ``"breast"``.
    :param samples: Benchmark rows with an added ``patch_idx`` column indexing ``patch_paths``.
    :param patch_paths: Absolute paths of the unique patches referenced by ``samples``.
    :param plausible_groups: Symmetric adjacency ``concept_group_idx -> plausible concept_group_idx``.
    """

    name: str
    samples: pd.DataFrame
    patch_paths: list[Path]
    plausible_groups: dict[int, set[int]]

    @property
    def patch_ids(self) -> list[str]:
        """Patch identifiers (``{dataset}/{wsi_id}_{x}_{y}.png``), aligned with ``patch_paths``."""
        return [f"{p.parent.name}/{p.name}" for p in self.patch_paths]


def load_concept_bank(path: Path) -> list[str]:
    """Load the concept bank (JSON list of concept strings)."""
    concept_bank = json.loads(path.read_text(encoding="utf-8"))
    if len(set(concept_bank)) != len(concept_bank):
        raise ValueError(f"Concept bank {path} contains duplicate concepts.")
    return concept_bank


def load_concept_groups(path: Path) -> list[list[str]]:
    """Load the concept groups (JSON list of synonym lists; list index = ``concept_group_idx``)."""
    return json.loads(path.read_text(encoding="utf-8"))


def build_concept_to_group_idx(concept_groups: list[list[str]]) -> dict[str, int]:
    """Map every concept to the index of its concept group."""
    return {concept: idx for idx, group in enumerate(concept_groups) for concept in group}


def load_plausible_groups(path: Path) -> dict[int, set[int]]:
    """Load ``related_concepts_{dataset}.json`` as a symmetric adjacency of plausible concept groups.

    The metadata calls these pairs "related concepts"; in the benchmark code they are
    referred to as *plausible* concepts (neither target nor implausible).
    """
    plausible: dict[int, set[int]] = {}
    for pair in json.loads(path.read_text(encoding="utf-8")):
        a, b = int(pair["concept_group_a_idx"]), int(pair["concept_group_b_idx"])
        plausible.setdefault(a, set()).add(b)
        plausible.setdefault(b, set()).add(a)
    return plausible


def load_dataset(benchmark_dir: Path, patches_dir: Path, name: str) -> BenchmarkDataset:
    """Load one benchmark dataset; rows whose patch file is missing are dropped with a warning.

    :param benchmark_dir: Folder with the published benchmark metadata files.
    :param patches_dir: Folder with the extracted patches (``{dataset}/...png``).
    :param name: Dataset name, e.g. ``"breast"``.
    :return: The loaded :class:`BenchmarkDataset`.
    """
    samples = pd.read_csv(benchmark_dir / f"benchmark_samples_{name}.csv")
    xy = samples["position"].map(ast.literal_eval)  # stored as e.g. "['21856', '35904']"
    samples["patch_path"] = [
        patches_dir / patch_path(name, wsi_id, int(x), int(y)) for wsi_id, (x, y) in zip(samples["wsi_id"], xy)
    ]

    unique_paths = list(dict.fromkeys(samples["patch_path"]))
    missing = [p for p in unique_paths if not p.exists()]
    if missing:
        logger.warning(
            f"[{name}] {len(missing):,} / {len(unique_paths):,} patches not found in {patches_dir / name}; "
            f"dropping their {samples['patch_path'].isin(missing).sum():,} benchmark rows. "
            f"Examples: {[str(p) for p in sorted(missing)[:3]]}"
        )
        samples = cast(pd.DataFrame, samples[~samples["patch_path"].isin(missing)].reset_index(drop=True))
        missing_set = set(missing)
        unique_paths = [p for p in unique_paths if p not in missing_set]

    path_to_idx = {p: i for i, p in enumerate(unique_paths)}
    samples["patch_idx"] = [path_to_idx[p] for p in samples["patch_path"]]
    samples = samples.drop(columns=["patch_path"])
    samples["positive_sample"] = samples["positive_sample"].astype(bool)

    plausible_groups = load_plausible_groups(benchmark_dir / f"related_concepts_{name}.json")
    logger.info(
        f"[{name}] {len(samples):,} benchmark rows, {len(unique_paths):,} unique patches, "
        f"{samples['target_concept_group_idx'].nunique()} target concept groups"
    )
    return BenchmarkDataset(name=name, samples=samples, patch_paths=unique_paths, plausible_groups=plausible_groups)


class PatchDataset(Dataset):
    """Torch dataset over patch files, applying a plugin's ``preprocess`` to each RGB image."""

    def __init__(self, paths: list[Path], preprocess: Callable[[Image.Image], Any]) -> None:
        """
        :param paths: Patch file paths.
        :param preprocess: Per-image transform (e.g. :meth:`ConceptModel.preprocess`).
        """
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Any:
        with Image.open(self.paths[idx]) as image:
            return self.preprocess(image.convert("RGB"))
