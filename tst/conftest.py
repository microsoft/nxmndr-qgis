# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Root pytest configuration for the plugin test tree (chunk 7 harness scaffold).

pytest configuration stays in ``pyproject.toml`` (``testpaths = ["tst"]``, owned by chunk 8);
markers and options are registered by ``tst/fixtures/_harness_plugin.py``.

Layout (see docs/rebuild/OWNERSHIP.md "Files outside src/"):

    tst/conftest.py                  this file (chunk 7)
    tst/fixtures/_harness_*.py       harness helpers; not collected (chunk 7)
    tst/integration/                 headless QGIS and cross-process tests (chunk 7)
    tst/integration/headless/        run_qgis_offscreen.sh + pyqgis_driver.py (PYQGIS_STARTUP)
    tst/unit/<area>/                 focused tests owned by feature chunks

``tst/`` has no ``__init__.py`` files: name test modules ``test_<area>_*.py`` and helpers
``_<area>_*.py`` so basenames never collide.

Dev loop (macOS arm64; pytest runs in the dev/test venv ``<venv>``, never in QGIS's Python):

    <venv>/bin/python -m pytest tst
    <venv>/bin/python -m pytest tst -m qgis                # headless QGIS only
    <venv>/bin/python -m pytest tst -m worker \\
        --backend-root /path/to/nxmndr/nxmndr                                        # tiny model

Required CI lanes add ``--require-prereqs`` so a missing QGIS, profile, worker Python or
backend checkout fails instead of skipping.
"""

import os
import sys

_FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
if _FIXTURES not in sys.path:
    sys.path.insert(0, _FIXTURES)

pytest_plugins = ("pytester", "_harness_plugin")
