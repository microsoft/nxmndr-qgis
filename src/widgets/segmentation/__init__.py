# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Segmentation widget for interactive annotation and embedding-based segmentation.

Supports three modes:
1. SNIC Auto-Segment (default): Superpixel segmentation on embeddings
2. Model Head: Run model decoder on full viewport
3. Interactive Prompts: Geo-SAM style point/box prompting
"""

from .segmentation_widget import SegmentationWidget

__all__ = ["SegmentationWidget"]
