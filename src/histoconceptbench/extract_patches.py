# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Extract the benchmark patches from locally downloaded TCGA whole-slide images.

The benchmark metadata only references patches by slide and position. This script
reads the ``benchmark_samples_{dataset}.csv`` files of the configured datasets,
collects the unique ``(wsi_id, x, y)`` patch locations per dataset (a patch can appear
in several rows, e.g. as a sample for multiple target concepts), and extracts each one
exactly once.

Patches follow the PathGen convention: a 672 x 672 px region read at the slide's
highest resolution (OpenSlide level 0), with ``position = [x, y]`` as the top-left
corner in level-0 pixel coordinates. Each patch is saved as
``{patches_dir}/{dataset}/{wsi_id}_{x}_{y}.png`` (see :func:`.data.patch_path`), which
is the layout the benchmark expects for its ``patches_dir``. Slides are processed in
parallel (``num_workers`` processes, one slide per task). Existing files are skipped and
patches are written atomically, so interrupted runs can be resumed safely.

Slides are looked up directly as ``{slide_dir}/{file_id}/{wsi_id}.svs`` (the layout created
by the GDC Data Transfer Tool, ``gdc-client download``; the GDC ``file_id`` of every slide is
listed in the benchmark files) or ``{slide_dir}/{wsi_id}.svs`` (a flat folder). Only slides
not found there are searched recursively in ``slide_dir`` by file name (``{wsi_id}.svs``),
which can be slow for large folders on network file systems.

Configuration is managed via Hydra; the default config is ``configs/extract_patches.yaml``
at the repository root. Usage:

    python -m histoconceptbench.extract_patches \\
        benchmark_dir=/path/to/benchmark_metadata \\
        slide_dir=/path/to/tcga_slides \\
        patches_dir=/path/to/benchmark_patches \\
        'datasets=[lung,renal]'
"""

from __future__ import annotations

import ast
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import cast

import hydra
import openslide
import pandas as pd
from omegaconf import DictConfig

from .data import patch_path
from .run import CONFIG_DIR

logger = logging.getLogger(__name__)

PATCH_SIZE = (672, 672)


def load_patch_locations(benchmark_dir: Path, datasets: list[str]) -> pd.DataFrame:
    """Read the benchmark sample files of the given datasets; return unique ``(dataset, wsi_id, file_id, x, y)`` rows."""
    paths = {name: benchmark_dir / f"benchmark_samples_{name}.csv" for name in datasets}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Benchmark sample file(s) not found: {missing}")

    samples = pd.concat(
        [pd.read_csv(path)[["wsi_id", "file_id", "position"]].assign(dataset=name) for name, path in paths.items()]
    )
    xy = samples["position"].map(ast.literal_eval)  # stored as e.g. "['21856', '35904']"
    locations = pd.DataFrame(
        {
            "dataset": samples["dataset"],
            "wsi_id": samples["wsi_id"],
            "file_id": samples["file_id"],
            "x": xy.str[0].astype(int),
            "y": xy.str[1].astype(int),
        }
    ).drop_duplicates()
    logger.info(f"Datasets {datasets}: {len(samples):,} benchmark rows -> {len(locations):,} unique patches")
    return locations


def find_slides(slide_dir: Path, slides: dict[str, str]) -> dict[str, Path]:
    """Locate slide files; slides that cannot be found are omitted from the result.

    Tries ``{slide_dir}/{file_id}/{wsi_id}.svs`` and ``{slide_dir}/{wsi_id}.svs`` first, and
    searches ``slide_dir`` recursively only for the slides not found there.

    :param slide_dir: Folder containing the slides.
    :param slides: ``wsi_id -> file_id`` of the slides to find.
    :return: ``wsi_id -> path`` of the slides that were found.
    """
    found: dict[str, Path] = {}
    for wsi_id, file_id in slides.items():
        for candidate in (slide_dir / file_id / f"{wsi_id}.svs", slide_dir / f"{wsi_id}.svs"):
            if candidate.is_file():
                found[wsi_id] = candidate
                break
    remaining = set(slides) - set(found)
    if remaining:
        logger.info(f"{len(remaining)} slides not at the expected paths; searching {slide_dir} recursively")
        for path in slide_dir.rglob("*.svs"):
            if path.stem in remaining:
                found[path.stem] = path
                remaining.discard(path.stem)
                if not remaining:
                    break
    return found


def _extract_slide(slide_path: Path, out_paths: list[Path], positions: list[tuple[int, int]]) -> int:
    """Extract and save the requested patches of one slide; returns the number of patches written."""
    with openslide.OpenSlide(slide_path) as slide:
        for out_path, (x, y) in zip(out_paths, positions):
            patch = slide.read_region((x, y), 0, PATCH_SIZE).convert("RGB")
            # Write to a temporary file and rename, so an interrupted run never leaves a truncated
            # PNG behind (which would be skipped as "already present" on resume). The slide's ICC
            # profile is not embedded (OpenSlide attaches it; some exceed Pillow's PNG metadata
            # limit on reading); pixel values are unaffected.
            tmp_path = out_path.with_name(out_path.name + ".tmp")
            patch.save(tmp_path, format="PNG", icc_profile=None)
            tmp_path.replace(out_path)
    return len(out_paths)


def extract_patches(
    locations: pd.DataFrame,
    slide_dir: Path,
    patches_dir: Path,
    num_workers: int,
    max_slides: int | None = None,
) -> None:
    """Extract all patch locations, opening each slide once and processing slides in parallel.

    :param locations: Unique ``(dataset, wsi_id, file_id, x, y)`` rows from :func:`load_patch_locations`.
    :param slide_dir: Folder containing the slides (see :func:`find_slides`).
    :param patches_dir: Output folder (``{dataset}/{wsi_id}_{x}_{y}.png``).
    :param num_workers: Number of worker processes (one slide per task).
    :param max_slides: If set, only process the first ``max_slides`` slides (for testing).
    """
    slide_groups = list(locations.groupby(["dataset", "wsi_id", "file_id"]))
    if max_slides is not None:
        slide_groups = slide_groups[:max_slides]
        logger.info(f"Restricting to the first {len(slide_groups)} slides (max_slides)")

    # Patches still to extract per slide (existing files are skipped).
    pending: list[tuple[str, str, str, list[tuple[int, int]]]] = []
    n_skipped = 0
    for group_key, patches in slide_groups:
        dataset, wsi_id, file_id = cast(tuple[str, str, str], group_key)
        positions = [
            (x, y)
            for x, y in zip(patches["x"], patches["y"])
            if not (patches_dir / patch_path(dataset, wsi_id, x, y)).exists()
        ]
        n_skipped += len(patches) - len(positions)
        if positions:
            pending.append((dataset, wsi_id, file_id, positions))

    slide_paths = find_slides(slide_dir, {wsi_id: file_id for _, wsi_id, file_id, _ in pending})
    tasks: list[tuple[str, Path, list[Path], list[tuple[int, int]]]] = []
    missing_slides: list[str] = []
    for dataset, wsi_id, _, positions in pending:
        if wsi_id not in slide_paths:
            missing_slides.append(wsi_id)
            continue
        (patches_dir / dataset).mkdir(parents=True, exist_ok=True)
        out_paths = [patches_dir / patch_path(dataset, wsi_id, x, y) for x, y in positions]
        tasks.append((f"{dataset}/{wsi_id}", slide_paths[wsi_id], out_paths, positions))

    n_todo = sum(len(task[2]) for task in tasks)
    logger.info(
        f"{len(slide_groups)} slides: {n_skipped:,} patches already present, "
        f"{n_todo:,} to extract from {len(tasks)} slides with {num_workers} workers"
    )

    n_written = 0
    failed_slides: list[str] = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_extract_slide, *task[1:]): task[0] for task in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                n = future.result()
            except Exception as e:  # keep going; failed slides are reported at the end
                logger.error(f"[{i}/{len(tasks)}] {name}: failed ({e})")
                failed_slides.append(name)
                continue
            n_written += n
            logger.info(f"[{i}/{len(tasks)}] {name}: {n} patches ({n_written:,}/{n_todo:,})")

    logger.info(f"Done: {n_written:,} patches written, {n_skipped:,} already present.")
    if missing_slides:
        logger.warning(
            f"{len(missing_slides)} slides not found in {slide_dir}, their patches were skipped:\n"
            + "\n".join(f"  {s}.svs" for s in missing_slides)
        )
    if failed_slides:
        logger.warning(f"{len(failed_slides)} slides failed; rerun to retry them:\n" + "\n".join(failed_slides))


def _available_cpus() -> int:
    """Number of CPUs available to this process (e.g. a SLURM allocation), falling back to the CPU count."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available on all platforms
        return os.cpu_count() or 1


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="extract_patches")
def main(cfg: DictConfig) -> None:
    """Extract the benchmark patches of all configured datasets."""
    num_workers = cfg.num_workers if cfg.num_workers is not None else _available_cpus()
    locations = load_patch_locations(Path(cfg.benchmark_dir), list(cfg.datasets))
    extract_patches(locations, Path(cfg.slide_dir), Path(cfg.patches_dir), num_workers, cfg.max_slides)


if __name__ == "__main__":
    main()
