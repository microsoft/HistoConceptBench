# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Concept benchmark: evaluate concept models on the PathGen-based concept benchmark.

Implement a :class:`ConceptModel` plugin and run ``python -m histoconceptbench``
(see :mod:`.run` and :mod:`.concept_models`).
"""

from .concept_models import ConceptModel, ConceptOutput, DummyConceptModel

__all__ = ["ConceptModel", "ConceptOutput", "DummyConceptModel"]
