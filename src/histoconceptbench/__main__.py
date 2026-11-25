# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Entrypoint: ``python -m histoconceptbench [hydra overrides]`` (see :mod:`.run`)."""

from .run import main

if __name__ == "__main__":
    main()
