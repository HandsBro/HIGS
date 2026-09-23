from dataclasses import dataclass, field

import numpy as np
import torch

from .config import ExperimentConfig


@dataclass
class ExperimentState:
    device: torch.device
    alphas_gt: np.ndarray
    betas_gt: np.ndarray
    etas_gt: np.ndarray
    alphas_estimate: np.ndarray
    betas_estimate: np.ndarray
    etas_estimate: np.ndarray
    alphas_prior: np.ndarray
    betas_prior: np.ndarray
    etas_prior: np.ndarray
    node_task_coverage: list[set[int]]
    total_observations: int = 0
    total_queries: int = 0
    alpha_mae_history: list[float] = field(default_factory=list)
    beta_mae_history: list[float] = field(default_factory=list)
    eta_mae_history: list[float] = field(default_factory=list)
    beta_inference_ids: set[int] = field(default_factory=set)
    eta_inference_ids: set[int] = field(default_factory=set)

    @classmethod
    def create(
        cls,
        config: ExperimentConfig,
        node_count: int,
        task_count: int,
    ) -> "ExperimentState":
        gt_rng = np.random.default_rng(config.gt_seed)
        alphas_gt = np.asarray(config.worker_pool[: config.workers], dtype=float)
        betas_gt = np.empty(node_count, dtype=float)
        etas_gt = np.empty(task_count, dtype=float)
        for node_id in range(node_count):
            if node_id % 10 == 0:
                betas_gt[node_id] = gt_rng.uniform(0.001, 0.01)
            else:
                betas_gt[node_id] = gt_rng.lognormal(mean=-1, sigma=0.5)
        for task_id in range(task_count):
            if task_id % 10 == 5:
                etas_gt[task_id] = gt_rng.uniform(0.001, 0.01)
            else:
                etas_gt[task_id] = gt_rng.lognormal(mean=-1, sigma=1)
        alphas_estimate = np.random.uniform(0.5, 1.5, config.workers)
        betas_estimate = np.random.lognormal(mean=1, sigma=0.1, size=node_count)
        etas_estimate = np.random.lognormal(mean=1, sigma=0.1, size=task_count)
        device = torch.device(
            f"cuda:{config.gpu_id}" if torch.cuda.is_available() else "cpu"
        )
        return cls(
            device=device,
            alphas_gt=alphas_gt,
            betas_gt=betas_gt,
            etas_gt=etas_gt,
            alphas_estimate=alphas_estimate,
            betas_estimate=betas_estimate,
            etas_estimate=etas_estimate,
            alphas_prior=alphas_estimate.copy(),
            betas_prior=betas_estimate.copy(),
            etas_prior=etas_estimate.copy(),
            node_task_coverage=[set() for _ in range(node_count)],
        )

    def record_metrics(self) -> None:
        alpha_mae = np.mean(np.abs(self.alphas_gt - self.alphas_estimate))
        self.alpha_mae_history.append(float(alpha_mae))
        if self.beta_inference_ids:
            beta_mae = np.mean(
                [
                    abs(self.betas_estimate[index] - self.betas_gt[index])
                    for index in self.beta_inference_ids
                ]
            )
        else:
            beta_mae = 0.0
        self.beta_mae_history.append(float(beta_mae))
        if self.eta_inference_ids:
            eta_mae = np.mean(
                [
                    abs(self.etas_estimate[index] - self.etas_gt[index])
                    for index in self.eta_inference_ids
                ]
            )
        else:
            eta_mae = 0.0
        self.eta_mae_history.append(float(eta_mae))
