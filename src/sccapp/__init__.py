"""Surface protein prediction from single-cell RNA panels."""

from .config import ExperimentConfig

__all__ = ["ExperimentConfig", "ScCAPP", "run_experiment"]


def __getattr__(name: str):
    if name == "ScCAPP":
        from .model import ScCAPP

        return ScCAPP
    if name == "run_experiment":
        from .pipeline import run_experiment

        return run_experiment
    raise AttributeError(name)
