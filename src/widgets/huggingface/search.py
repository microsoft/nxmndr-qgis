# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Thin adapters to the nxmndr Hugging Face search helpers.

This keeps imports local/relative while still delegating to the installed
`nxmndr` package for the actual search implementation.
"""

from nxmndr.huggingface.search import (  # type: ignore
    HuggingFaceSearchResponse,
    parse_hf_search_results,
    search_huggingface_models,
)

__all__ = [
    "HuggingFaceSearchResponse",
    "parse_hf_search_results",
    "search_huggingface_models",
]
