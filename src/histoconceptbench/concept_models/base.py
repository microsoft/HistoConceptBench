# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""User plugin interface: compute concept activation scores for benchmark patches.

To evaluate a model on the benchmark, subclass :class:`ConceptModel` (typically in a new
module inside this ``concept_models`` package, see :mod:`.dummy` for a minimal example) and
point a ``models`` entry of the config at it via Hydra's ``_target_``, e.g.::

    models:
      my_clip:
        _target_: histoconceptbench.concept_models.my_clip.MyClipConceptModel
        batch_size: 128
        checkpoint: /path/to/weights.pt   # any extra constructor arguments

The benchmark then calls, per model:

  1. :meth:`ConceptModel.setup` once, with the full concept bank (a list of concept
     strings) -- load weights and encode/cache everything that depends only on the
     concept bank here (e.g. text embeddings). The model is reused for all datasets.
  2. :meth:`ConceptModel.preprocess` for every patch (a 672 x 672 RGB ``PIL.Image``),
     inside DataLoader worker processes -- put per-image transforms here so they run
     in parallel.
  3. :meth:`ConceptModel.collate` to combine a list of preprocessed patches into a batch.
  4. :meth:`ConceptModel.compute_activations` per batch, returning a
     :class:`ConceptOutput` with one activation score per (patch, concept-bank entry), and
     optionally the model's patch representations (embeddings).

Activation scores can be any real-valued scores where higher means stronger evidence for
the presence of the concept; only their ranking across patches matters (the benchmark is AUROC-based). Concepts a
model cannot score may be set to ``NaN`` (they are then treated as "not predicted").

Minimal example for a CLIP-style model::

    class MyClipConceptModel(ConceptModel):
        def __init__(self, checkpoint: str, batch_size: int = 64):
            super().__init__(batch_size=batch_size)
            self.checkpoint = checkpoint

        def setup(self, concept_bank, device):
            self.device = device
            self.model, self.transform, self.tokenizer = load_my_clip(self.checkpoint, device)
            with torch.no_grad():
                text = self.model.encode_text(self.tokenizer(concept_bank).to(device))
            self.text_emb = torch.nn.functional.normalize(text, dim=-1)

        def preprocess(self, image):
            return self.transform(image)  # -> (3, H, W) tensor

        @torch.no_grad()
        def compute_activations(self, batch, return_embeddings=False):
            img = self.model.encode_image(batch.to(self.device))
            img_n = torch.nn.functional.normalize(img, dim=-1)
            return ConceptOutput(
                activations=(img_n @ self.text_emb.T).cpu().numpy(),
                embeddings=img.cpu().numpy() if return_embeddings else None,
            )
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image


@dataclass
class ConceptOutput:
    """Output of :meth:`ConceptModel.compute_activations` for one batch.

    :param activations: Array of shape ``(batch_size, n_concepts)``, column ``j``
        aligned with ``concept_bank[j]``. May contain ``NaN`` for concepts the model
        cannot score.
    :param embeddings: Optional array of shape ``(batch_size, embedding_dim)`` with the
        model's patch representations. Only required when ``return_embeddings=True``.
    """

    activations: np.ndarray | torch.Tensor
    embeddings: np.ndarray | torch.Tensor | None = None


class ConceptModel(ABC):
    """Base class for benchmark plugins (see module docstring)."""

    def __init__(self, batch_size: int = 64) -> None:
        """:param batch_size: Number of patches per :meth:`compute_activations` call."""
        self.batch_size = batch_size

    @abstractmethod
    def setup(self, concept_bank: list[str], device: str) -> None:
        """Prepare the model for the given concept bank; called once before any patches.

        :param concept_bank: Concept strings; activations must follow this order.
        :param device: ``"cuda"`` or ``"cpu"``.
        """

    def preprocess(self, image: Image.Image) -> Any:
        """Transform one RGB patch; runs in DataLoader worker processes. Default: identity."""
        return image

    def collate(self, items: list[Any]) -> Any:
        """Combine preprocessed patches into a batch. Default: stack tensors, else keep a list."""
        if all(isinstance(item, torch.Tensor) for item in items):
            return torch.stack(items)
        return items

    @abstractmethod
    def compute_activations(self, batch: Any, return_embeddings: bool = False) -> ConceptOutput:
        """Compute concept activations (and optionally embeddings) for one batch.

        :param batch: Output of :meth:`collate`.
        :param return_embeddings: If True, also return the patch representations.
        :return: :class:`ConceptOutput` with ``(batch_size, n_concepts)`` activations.
        """
