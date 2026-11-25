# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Dummy concept model for testing the benchmark pipeline without a real model."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .base import ConceptModel, ConceptOutput


class DummyConceptModel(ConceptModel):
    """Cheap, deterministic stand-in model for testing the benchmark pipeline.

    Represents each patch by its downsampled pixels and scores concepts with a fixed
    random linear projection. Activations carry no real concept information, so
    target-concept AUROCs should hover around 0.5.
    """

    def __init__(
        self,
        batch_size: int = 64,
        image_size: int = 16,
        embedding_dim: int = 64,
        nan_fraction: float = 0.0,
        seed: int = 0,
    ) -> None:
        """
        :param batch_size: Patches per batch.
        :param image_size: Side length patches are downsampled to before projection.
        :param embedding_dim: Size of the returned dummy embeddings.
        :param nan_fraction: Fraction of concepts that always return ``NaN``, to test
            the handling of concepts a model cannot score.
        :param seed: Seed for the random projections.
        """
        super().__init__(batch_size=batch_size)
        self.image_size = image_size
        self.embedding_dim = embedding_dim
        self.nan_fraction = nan_fraction
        self.seed = seed

    def setup(self, concept_bank: list[str], device: str) -> None:
        """Draw the fixed random projections for the given concept bank."""
        rng = np.random.default_rng(self.seed)
        n_features = 3 * self.image_size**2
        self.embedding_proj = rng.standard_normal((n_features, self.embedding_dim)).astype(np.float32)
        self.concept_proj = rng.standard_normal((self.embedding_dim, len(concept_bank))).astype(np.float32)
        self.nan_concepts = rng.random(len(concept_bank)) < self.nan_fraction

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Downsample the patch to ``image_size`` and flatten it to a feature vector."""
        small = np.asarray(image.resize((self.image_size, self.image_size)), dtype=np.float32) / 255.0
        return torch.from_numpy(small.reshape(-1))

    def compute_activations(self, batch: torch.Tensor, return_embeddings: bool = False) -> ConceptOutput:
        """Project the pixel features to embeddings and the embeddings to concept scores."""
        embeddings = batch.numpy() @ self.embedding_proj
        activations = embeddings @ self.concept_proj
        activations[:, self.nan_concepts] = np.nan
        return ConceptOutput(activations=activations, embeddings=embeddings if return_embeddings else None)
