from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ExperimentConfig:
    hierarchy_path: Path = PROJECT_ROOT / "data" / "hierarchy.json"
    test_set_path: Path = PROJECT_ROOT / "data" / "test_set.json"
    dataset_name: str = "Amazon"
    gt_seed: int = 20260910
    gpu_id: int = 0
    num_batches: int = 1
    threshold: float = 0.90
    workers: int = 5
    shared_anchor_count: int = 3
    anchor_pool_size: int = 50
    time_weight: float = 0.3
    max_selection: int = 80
    max_tasks: int = 200 #1000
    worker_pool: tuple[float, ...] = (-2.0, 0.0, 3.0, -1.0, 1.0, -1.0, 1.0)
    alpha_prior_mean: float = 0.0
    beta_prior_mean: float = 1.0
    em_batch_size_per_worker: int = 10000
    adam_iterations: int = 50
    adam_learning_rate: float = 0.05
    em_iterations: int = 10
    gold_label_weight: float = 5.0
    min_posterior_error: float = 0.01
    base_response_time: float = 1.0
    response_time_scale: float = 1.0
    response_time_std: float = 0.5
    epsilon: float = 1e-3
    effort_gamma: float = 1.0
    coverage_bonus_weight: float = 0.0

    @property
    def em_batch_size(self) -> int:
        return self.workers * self.em_batch_size_per_worker

    def validate(self) -> None:
        if self.workers <= 0:
            raise ValueError("workers must be positive")
        if self.workers > len(self.worker_pool):
            raise ValueError("workers cannot exceed the worker_pool size")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.shared_anchor_count < 0:
            raise ValueError("shared_anchor_count cannot be negative")
        if self.anchor_pool_size < 0:
            raise ValueError("anchor_pool_size cannot be negative")
        if (
            self.shared_anchor_count > 0
            and self.anchor_pool_size <= self.shared_anchor_count
        ):
            raise ValueError(
                "anchor_pool_size must exceed shared_anchor_count because "
                "the root anchor is reserved"
            )
        if self.max_tasks <= 0:
            raise ValueError("max_tasks must be positive")
