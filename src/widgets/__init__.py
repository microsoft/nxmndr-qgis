# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Widget package for model selection and management.

The exports are lazy (PEP 562): this package is imported whenever any submodule is
(``from .widgets.tiling import ...``), and it is on the plugin-load path, so it must
not import Quick Labels, PIL, cv2, rasterio, nxmndr or torch through its submodules
(CONTRACTS.md 1.4). A name is imported from its submodule on first attribute access.
"""

import importlib

_EXPORTS = {
    "ModelSourceSelector": ".model_source_selector",
    "HuggingFaceWidget": ".huggingface",
    "SearchManager": ".huggingface",
    "ModelResultList": ".huggingface",
    "SearchResultWidget": ".search_result",
    "LocalFileWidget": ".local_widget",
    "WorkflowManagerWidget": ".workflow_manager",
    "QuickLabelsWidget": ".quick_labels_widget",
    "PreviousModelsWidget": ".previous_models_widget",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
