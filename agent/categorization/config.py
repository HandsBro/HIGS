from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_VERSION = "amazon-product-five-worker-v11-embedding-siblings"
EPSILON = 1e-6


@dataclass(frozen=True)
class HIGSConfig:
    threshold: float = 0.90
    shared_anchor_count: int = 2
    anchor_pool_size: int = 8
    max_query_rounds: int = 24
    em_iterations: int = 6
    adam_steps: int = 30
    em_window: int = 300
    sibling_top_k: int = 15
    time_weight: float = 0.0
    gold_label_weight: float = 5.0
    min_accuracy: float = 0.05
    coverage_bonus_weight: float = 0.01
    seed: int = 20260929

    def validate(self, taxonomy_nodes: int) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        nonnegative = {
            "shared_anchor_count": self.shared_anchor_count,
            "anchor_pool_size": self.anchor_pool_size,
            "max_query_rounds": self.max_query_rounds,
            "time_weight": self.time_weight,
        }
        for name, value in nonnegative.items():
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.shared_anchor_count > max(0, self.anchor_pool_size - 1):
            raise ValueError(
                "anchor_pool_size must leave room for the root and shared anchors"
            )
        if self.max_query_rounds > taxonomy_nodes - 1:
            raise ValueError(
                "max_query_rounds cannot exceed the non-root taxonomy nodes"
            )
        if self.em_iterations <= 0 or self.adam_steps <= 0 or self.em_window <= 0:
            raise ValueError("EM iterations, Adam steps, and EM window must be positive")
        if self.sibling_top_k <= 0:
            raise ValueError("sibling_top_k must be positive")
