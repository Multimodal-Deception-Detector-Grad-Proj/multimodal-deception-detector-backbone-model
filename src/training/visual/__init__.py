"""Visual training public API.

Imports are lazy so using a model or dataset does not require optional plotting
packages, nor initialise unrelated extraction/EDA code.
"""
from __future__ import annotations

from importlib import import_module

__all__ = [
    "CachedFeatureLoader", "FeatureSelector", "SequenceData", "SpeakerParser", "Standardizer",
    "VisualSequenceDataset", "Evaluator", "Experiment", "ExperimentResult", "RNNClassifier",
    "EvalPlots", "TrainingPlots", "SpeakerSplitter", "Trainer", "set_seed", "MockFeatureLoader",
]

_EXPORTS = {
    "CachedFeatureLoader": (".dataset", "CachedFeatureLoader"),
    "FeatureSelector": (".dataset", "FeatureSelector"),
    "SequenceData": (".dataset", "SequenceData"),
    "SpeakerParser": (".dataset", "SpeakerParser"),
    "Standardizer": (".dataset", "Standardizer"),
    "VisualSequenceDataset": (".dataset", "VisualSequenceDataset"),
    "Evaluator": (".evaluator", "Evaluator"),
    "Experiment": (".experiment", "Experiment"),
    "ExperimentResult": (".experiment", "ExperimentResult"),
    "RNNClassifier": (".model", "RNNClassifier"),
    "EvalPlots": (".plots", "EvalPlots"),
    "TrainingPlots": (".plots", "TrainingPlots"),
    "SpeakerSplitter": (".splits", "SpeakerSplitter"),
    "Trainer": (".trainer", "Trainer"),
    "set_seed": (".utils", "set_seed"),
    "MockFeatureLoader": (".mock", "MockFeatureLoader"),
}


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
