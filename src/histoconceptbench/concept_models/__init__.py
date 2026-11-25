# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Concept model plugins: the :class:`ConceptModel` interface and its implementations.

Add a new model as a separate module in this package (see :mod:`.base` for the interface
and :mod:`.dummy` for a minimal example) and reference it in the config via
``_target_: histoconceptbench.concept_models.<module>.<ClassName>``.
"""

from .base import ConceptModel, ConceptOutput
from .dummy import DummyConceptModel

__all__ = ["ConceptModel", "ConceptOutput", "DummyConceptModel"]
