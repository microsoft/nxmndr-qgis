# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Inference package.

Backends and shared orchestration utilities for local and remote inference.
"""

from . import backends
from .backends import *  # noqa: F401,F403

__all__ = backends.__all__
