# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""PathGen-CLIP-L concept model: image-text cosine similarity in the CLIP embedding space.

PathGen-CLIP-L (Sun et al., 2024, https://huggingface.co/jamessyx/PathGen-CLIP-L) is an
OpenCLIP ViT-L/14 trained on PathGen-1.6M. Concept activation scores are the cosine
similarities between each patch's image embedding and each concept's text embedding:

  - model and preprocessing from ``open_clip.create_model_and_transforms("ViT-L-14",
    pretrained=<checkpoint>)`` (fp32; eval transform: bicubic resize of the shorter side to
    224 px, 224 px center crop, OpenAI CLIP mean/std normalization),
  - text = the concept strings as-is (``prompt_template="{}"``), tokenized with the
    ViT-L-14 OpenCLIP tokenizer,
  - image and text embeddings L2-normalized, activations = their dot product (no logit
    scale; it would not change the AUROC-based metrics anyway),
  - returned embeddings = the raw (pre-normalization) image embeddings.

Config example::

    models:
      pathgen_clip_l:
        _target_: histoconceptbench.concept_models.pathgen_clip.PathGenCLIPConceptModel
        batch_size: 128
        checkpoint_path: null   # null -> download pathgen-clip-l.pt from the Hugging Face Hub
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

import open_clip
import torch
from PIL import Image

from .base import ConceptModel, ConceptOutput

logger = logging.getLogger(__name__)

HF_REPO_ID = "jamessyx/PathGen-CLIP-L"
HF_FILENAME = "pathgen-clip-l.pt"
ARCHITECTURE = "ViT-L-14"


class PathGenCLIPConceptModel(ConceptModel):
    """PathGen-CLIP-L with cosine-similarity concept activations (see module docstring)."""

    def __init__(
        self,
        batch_size: int = 128,
        checkpoint_path: str | None = None,
        prompt_template: str = "{}",
        text_batch_size: int = 256,
    ) -> None:
        """
        :param batch_size: Patches per batch.
        :param checkpoint_path: Local path to ``pathgen-clip-l.pt``. If ``None``, the checkpoint
            is downloaded from the Hugging Face Hub (``jamessyx/PathGen-CLIP-L``) and cached.
        :param prompt_template: Format string applied to each concept before text encoding,
            e.g. ``"An H&E image of {}"``. Default ``"{}"`` embeds the raw concept strings.
        :param text_batch_size: Concepts per text-encoder forward pass in :meth:`setup`.
        """
        super().__init__(batch_size=batch_size)
        self.checkpoint_path = checkpoint_path
        self.prompt_template = prompt_template
        self.text_batch_size = text_batch_size

    def setup(self, concept_bank: list[str], device: str) -> None:
        """Load PathGen-CLIP-L and encode (and normalize) the concept bank once."""
        checkpoint = self.checkpoint_path
        if checkpoint is None:
            from huggingface_hub import hf_hub_download

            checkpoint = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
        logger.info(f"Loading PathGen-CLIP-L ({ARCHITECTURE}) from {checkpoint}")
        model, _, transform = open_clip.create_model_and_transforms(ARCHITECTURE, pretrained=checkpoint)
        self.transform = cast(Callable[[Image.Image], torch.Tensor], transform)
        self.model: Any = model.to(device).eval()
        # get_tokenizer is typed as a union of tokenizers; for ViT-L-14 it returns token ids as a tensor.
        self.tokenizer = cast(Callable[[list[str]], torch.Tensor], open_clip.get_tokenizer(ARCHITECTURE))
        self.device = device

        texts = [self.prompt_template.format(concept) for concept in concept_bank]
        text_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), self.text_batch_size):
                tokens = self.tokenizer(texts[i : i + self.text_batch_size]).to(device)
                text_embeddings.append(self.model.encode_text(tokens))
        self.text_embeddings = torch.nn.functional.normalize(torch.cat(text_embeddings), dim=-1)
        logger.info(f"Encoded {len(texts)} concepts (e.g. {texts[0]!r})")

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Apply the OpenCLIP ViT-L-14 eval transform (resize, center crop, normalize); set in :meth:`setup`."""
        return self.transform(image)

    @torch.no_grad()
    def compute_activations(self, batch: torch.Tensor, return_embeddings: bool = False) -> ConceptOutput:
        """Cosine similarity between L2-normalized image and concept text embeddings."""
        image_embeddings = self.model.encode_image(batch.to(self.device, non_blocking=True))
        activations = torch.nn.functional.normalize(image_embeddings, dim=-1) @ self.text_embeddings.T
        return ConceptOutput(
            activations=activations.cpu(),
            embeddings=image_embeddings.cpu() if return_embeddings else None,
        )
