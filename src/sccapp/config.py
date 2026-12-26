"""Model settings and experiment configuration."""

from dataclasses import dataclass
from pathlib import Path

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.001
DROPOUT = 0.2
WITHIN_WEIGHT = 0.5
STATE_WEIGHT = 0.05
DECISION_POWER = 1.0
BATCH_SIZE = 512
MAX_EPOCHS = 96
MIN_EPOCHS = 24
PATIENCE = 16
PANEL_SIZES = (100, 200, 500)


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment can cover several panels and independent seeds."""

    output_root: Path = Path("results_sccapp")
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    panel_sizes: tuple[int, ...] = ()
    n_epochs: int = MAX_EPOCHS
    device: str = "auto"
    graphs: bool = True
    weights_root: Path | None = None
    skip_existing: bool = False
    verbose: bool = True

    def __post_init__(self):
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Provide distinct nonnegative seeds")
        if any(k < 1 for k in self.panel_sizes) or len(set(self.panel_sizes)) != len(
            self.panel_sizes
        ):
            raise ValueError("Panel sizes must be distinct positive integers")
        if self.n_epochs < 1:
            raise ValueError("The epoch count must be positive")
        if self.device not in {"cpu", "cuda", "auto"}:
            raise ValueError("Choose cpu, cuda or auto")
