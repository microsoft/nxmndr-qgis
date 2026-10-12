# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Put the plugin's src/ on sys.path so ``import contracts`` works (stdlib only)."""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
