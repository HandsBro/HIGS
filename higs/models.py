from dataclasses import dataclass, field

import numpy as np


@dataclass
class Label:
    image_idx: int
    node_id: int
    target_id: int
    task_id: int
    labeler_id: int
    label: int
    response_time: float


@dataclass
class ObservationDataset:
    image_ids: list[int] = field(default_factory=list)
    num_labels: int = 0
    num_labelers: int = 0
    next_image_idx: int = 0
    prior_z1: float = 0.5
    prob_z1: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    prob_z0: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    labels: list[Label] = field(default_factory=list)
    gold_image_indices: set[int] = field(default_factory=set)

    def task_labels(self, image_idx: int) -> list[int]:
        return [label.label for label in self.labels if label.image_idx == image_idx]
