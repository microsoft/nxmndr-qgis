# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Encoding manager for generating and caching model embeddings.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from qgis.core import QgsRectangle, QgsRasterLayer

from ...qgis_logging import get_qgis_logger
from ...plugin_settings import PluginSettings

logger = get_qgis_logger(__name__)


class EncodingManager:
    """Manage embedding generation and caching for segmentation workflows."""

    def __init__(self, settings: Optional[PluginSettings] = None):
        self.settings = settings or PluginSettings()
        self.cache_dir = self._get_cache_directory()
        self.cache_index_path = self.cache_dir / "cache_index.json"
        self.cache_index = self._load_cache_index()

    def _get_cache_directory(self) -> Path:
        """Get or create embeddings cache directory."""
        # Use plugin cache directory
        cache_root = Path(self.settings.get_cache_dir())
        embeddings_cache = cache_root / "embeddings"
        embeddings_cache.mkdir(parents=True, exist_ok=True)
        return embeddings_cache

    def _load_cache_index(self) -> Dict[str, Any]:
        """Load cache index from disk."""
        if not self.cache_index_path.exists():
            return {}

        try:
            with open(self.cache_index_path, "r") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed to load cache index: %s", exc)
            return {}

    def _save_cache_index(self) -> None:
        """Save cache index to disk."""
        try:
            with open(self.cache_index_path, "w") as f:
                json.dump(self.cache_index, f, indent=2)
        except Exception as exc:
            logger.warning("Failed to save cache index: %s", exc)

    def get_cache_key(
        self, layer: QgsRasterLayer, extent: QgsRectangle, model_info: Dict[str, Any]
    ) -> str:
        """
        Generate cache key for embeddings.

        Args:
            layer: Input raster layer
            extent: Geographic extent
            model_info: Model metadata

        Returns:
            SHA256 hash string as cache key
        """
        key_parts = [
            layer.source(),
            f"{extent.xMinimum():.6f}",
            f"{extent.yMinimum():.6f}",
            f"{extent.xMaximum():.6f}",
            f"{extent.yMaximum():.6f}",
            model_info.get("model_id", "unknown"),
            model_info.get("version", "v1"),
        ]

        key_str = "|".join(map(str, key_parts))
        return hashlib.sha256(key_str.encode()).hexdigest()

    def has_cached_embeddings(self, cache_key: str) -> bool:
        """
        Check if embeddings are cached for given key.

        Args:
            cache_key: Cache key to check

        Returns:
            True if cached embeddings exist
        """
        if cache_key not in self.cache_index:
            return False

        cached_path = Path(self.cache_index[cache_key]["path"])
        return cached_path.exists()

    def get_cached_path(self, cache_key: str) -> Optional[str]:
        """
        Get path to cached embeddings.

        Args:
            cache_key: Cache key

        Returns:
            Absolute path to cached embeddings file, or None if not found
        """
        if not self.has_cached_embeddings(cache_key):
            return None

        return self.cache_index[cache_key]["path"]

    def get_cache_metadata(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata about cached embeddings.

        Args:
            cache_key: Cache key

        Returns:
            Metadata dict or None if not found
        """
        if cache_key not in self.cache_index:
            return None

        return self.cache_index[cache_key]

    def cache_embeddings(
        self,
        cache_key: str,
        embeddings_path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Store embeddings in cache.

        Args:
            cache_key: Cache key
            embeddings_path: Path to embeddings file to cache
            metadata: Optional metadata to store

        Returns:
            Path to cached embeddings file
        """
        import datetime

        source_path = Path(embeddings_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

        # Copy to cache directory
        cached_path = self.cache_dir / f"{cache_key}.npz"

        try:
            shutil.copy(source_path, cached_path)
            logger.info("Cached embeddings to %s", cached_path)
        except Exception as exc:
            logger.error("Failed to cache embeddings: %s", exc)
            raise

        # Update cache index
        cache_entry = {
            "path": str(cached_path),
            "source": str(source_path),
            "cached_at": datetime.datetime.now().isoformat(),
            "size_bytes": cached_path.stat().st_size,
        }

        if metadata:
            cache_entry["metadata"] = metadata

        self.cache_index[cache_key] = cache_entry
        self._save_cache_index()

        return cached_path

    def clear_cache(self, cache_key: Optional[str] = None) -> None:
        """
        Clear cached embeddings.

        Args:
            cache_key: Specific key to clear, or None to clear all
        """
        if cache_key:
            # Clear specific entry
            if cache_key in self.cache_index:
                cached_path = Path(self.cache_index[cache_key]["path"])
                if cached_path.exists():
                    cached_path.unlink()
                del self.cache_index[cache_key]
                self._save_cache_index()
                logger.info("Cleared cache entry: %s", cache_key)
        else:
            # Clear all entries
            for entry in self.cache_index.values():
                cached_path = Path(entry["path"])
                if cached_path.exists():
                    cached_path.unlink()

            self.cache_index.clear()
            self._save_cache_index()
            logger.info("Cleared all cached embeddings")

    def get_cache_size(self) -> int:
        """
        Get total size of cache in bytes.

        Returns:
            Total cache size in bytes
        """
        total_size = 0
        for entry in self.cache_index.values():
            cached_path = Path(entry["path"])
            if cached_path.exists():
                total_size += cached_path.stat().st_size
        return total_size

    def list_cached_keys(self) -> list[str]:
        """
        List all cached embedding keys.

        Returns:
            List of cache keys
        """
        return list(self.cache_index.keys())
