"""Visual-modality EDA public API, with optional components imported lazily."""
from __future__ import annotations

from importlib import import_module

__all__ = [
    "ChunkPlanner", "DatasetPlots", "DiskCache", "EmotionPlots", "FeatureSet",
    "FeatureStore", "HFDatasetLoader", "LabelResolver", "OpenFaceTableStore", "QualityAuditor",
    "QualityPlots", "QualityThresholds", "SceneDetector", "StageReport", "VideoCatalog",
    "legacy_key", "params_key",
]


_EXPORTS = {
    "DiskCache": (".caching", "DiskCache"),
    "legacy_key": (".caching", "legacy_key"),
    "params_key": (".caching", "params_key"),
    "ChunkPlanner": (".chunking", "ChunkPlanner"),
    "HFDatasetLoader": ("src.dataset.visual_dataset", "HFDatasetLoader"),
    "LabelResolver": ("src.dataset.visual_dataset", "LabelResolver"),
    "VideoCatalog": ("src.dataset.visual_dataset", "VideoCatalog"),
    "FeatureSet": ("src.extractors.visual.features", "FeatureSet"),
    "FeatureStore": ("src.extractors.visual.features", "FeatureStore"),
    "OpenFaceTableStore": ("src.extractors.visual.openface_store", "OpenFaceTableStore"),
    "DatasetPlots": (".plots", "DatasetPlots"),
    "EmotionPlots": (".plots", "EmotionPlots"),
    "QualityPlots": (".plots", "QualityPlots"),
    "QualityAuditor": (".quality", "QualityAuditor"),
    "QualityThresholds": (".quality", "QualityThresholds"),
    "SceneDetector": (".scenes", "SceneDetector"),
    "StageReport": (".status", "StageReport"),
}


def __getattr__(name: str):
    """Load an EDA helper only when it is requested.

    This avoids importing ``visual_dataset`` while it is importing
    ``notebooks.eda.visual.status`` and keeps plotting dependencies optional.
    """
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
