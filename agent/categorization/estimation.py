import math
from typing import Any

import numpy as np

from .config import EPSILON, HIGSConfig
from .models import ObservationDataset


try:
    import torch
    import torch.nn.functional as functional
except ImportError:
    torch = None
    functional = None


def require_torch() -> Any:
    if torch is None or functional is None:
        raise RuntimeError(
            "PyTorch is required for an experiment run. Install requirements.txt; "
            "validation can run without PyTorch"
        )
    return torch


class ParameterEstimator:
    def __init__(
        self,
        worker_count: int,
        node_count: int,
        task_count: int,
        config: HIGSConfig,
        device: Any,
    ) -> None:
        self.config = config
        self.device = device
        self.alphas = np.ones(worker_count, dtype=np.float64)
        self.betas = np.ones(node_count, dtype=np.float64)
        self.etas = np.ones(task_count, dtype=np.float64)

    def expectation_step(
        self,
        dataset: ObservationDataset,
    ) -> tuple[np.ndarray, np.ndarray]:
        log_z1 = np.full(len(dataset.groups), math.log(0.5))
        log_z0 = np.full(len(dataset.groups), math.log(0.5))
        for group_idx, group in enumerate(dataset.groups):
            latent = self.betas[group.node_id] + self.etas[group.task_idx]
            for answer in group.answers:
                evidence = float(
                    np.clip(self.alphas[answer.worker_id] * latent, -50, 50)
                )
                if answer.answer == 1:
                    log_z1[group_idx] += -np.logaddexp(0.0, -evidence)
                    log_z0[group_idx] += -np.logaddexp(0.0, evidence)
                else:
                    log_z1[group_idx] += -np.logaddexp(0.0, evidence)
                    log_z0[group_idx] += -np.logaddexp(0.0, -evidence)
        maximum = np.maximum(log_z1, log_z0)
        z1 = np.exp(log_z1 - maximum)
        z0 = np.exp(log_z0 - maximum)
        total = z1 + z0
        z1 = z1 / total
        z0 = z0 / total
        for group_idx, group in enumerate(dataset.groups):
            if group.is_gold:
                z1[group_idx] = 1.0
                z0[group_idx] = 0.0
        return z1, z0

    def maximization_step(
        self,
        dataset: ObservationDataset,
        prob_z1: np.ndarray,
        prob_z0: np.ndarray,
    ) -> None:
        torch_module = require_torch()
        flat: list[tuple[int, int, int, int, float, int]] = []
        gold_groups = []
        for group_idx, group in enumerate(dataset.groups):
            gold_groups.append(group.is_gold)
            for answer in group.answers:
                flat.append(
                    (
                        answer.worker_id,
                        group.node_id,
                        group.task_idx,
                        answer.answer,
                        max(answer.latency_seconds, EPSILON),
                        group_idx,
                    )
                )
        if not flat:
            return
        worker_idx, node_idx, task_idx, values, latencies, group_idx = zip(*flat)
        alpha_tensor = torch_module.tensor(
            self.alphas,
            dtype=torch_module.float64,
            device=self.device,
            requires_grad=True,
        )
        log_beta_tensor = torch_module.tensor(
            np.log(np.clip(self.betas, EPSILON, None)),
            dtype=torch_module.float64,
            device=self.device,
            requires_grad=True,
        )
        log_eta_tensor = torch_module.tensor(
            np.log(np.clip(self.etas, EPSILON, None)),
            dtype=torch_module.float64,
            device=self.device,
            requires_grad=True,
        )
        optimizer = torch_module.optim.Adam(
            [alpha_tensor, log_beta_tensor, log_eta_tensor],
            lr=0.05,
        )
        worker_indices = torch_module.tensor(
            worker_idx,
            dtype=torch_module.long,
            device=self.device,
        )
        node_indices = torch_module.tensor(
            node_idx,
            dtype=torch_module.long,
            device=self.device,
        )
        task_indices = torch_module.tensor(
            task_idx,
            dtype=torch_module.long,
            device=self.device,
        )
        group_indices = torch_module.tensor(
            group_idx,
            dtype=torch_module.long,
            device=self.device,
        )
        observed = torch_module.tensor(
            values,
            dtype=torch_module.float64,
            device=self.device,
        )
        response_times = torch_module.tensor(
            latencies,
            dtype=torch_module.float64,
            device=self.device,
        )
        posterior_z1 = torch_module.tensor(
            prob_z1,
            dtype=torch_module.float64,
            device=self.device,
        )
        posterior_z0 = torch_module.tensor(
            prob_z0,
            dtype=torch_module.float64,
            device=self.device,
        )
        gold = torch_module.tensor(
            gold_groups,
            dtype=torch_module.bool,
            device=self.device,
        )
        observed_node_indices = torch_module.unique(node_indices)
        observed_task_indices = torch_module.unique(task_indices)
        for _ in range(self.config.adam_steps):
            optimizer.zero_grad()
            alpha = alpha_tensor[worker_indices]
            beta = torch_module.exp(log_beta_tensor[node_indices])
            eta = torch_module.exp(log_eta_tensor[task_indices])
            evidence = torch_module.clamp(alpha * (beta + eta), -50.0, 50.0)
            log_sigmoid = -functional.softplus(-evidence)
            log_one_minus = -functional.softplus(evidence)
            likelihood_z1 = (
                observed * log_sigmoid
                + (1.0 - observed) * log_one_minus
            )
            likelihood_z0 = (
                (1.0 - observed) * log_sigmoid
                + observed * log_one_minus
            )
            weights = torch_module.where(
                gold[group_indices],
                self.config.gold_label_weight,
                1.0,
            )
            label_loss = -(
                weights
                * (
                    posterior_z1[group_indices] * likelihood_z1
                    + posterior_z0[group_indices] * likelihood_z0
                )
            ).sum()
            effort = alpha**2 / (alpha**2 + 1.0) ** 2
            latency_mean = effort / (beta + eta + 1e-3)
            time_loss = (
                (torch_module.log(response_times) - latency_mean) ** 2
                / (2 * 0.5**2)
            ).sum()
            regularization = (
                0.5 * torch_module.sum(alpha_tensor**2)
                + 0.5
                * torch_module.sum(log_beta_tensor[observed_node_indices] ** 2)
                + 0.5
                * torch_module.sum(log_eta_tensor[observed_task_indices] ** 2)
            )
            loss = (
                label_loss
                + self.config.time_weight * time_loss
                + regularization
            )
            loss.backward()
            optimizer.step()
        self.alphas = alpha_tensor.detach().cpu().numpy()
        self.betas = torch_module.exp(log_beta_tensor).detach().cpu().numpy()
        self.etas = torch_module.exp(log_eta_tensor).detach().cpu().numpy()

    def fit(self, dataset: ObservationDataset) -> None:
        for _ in range(self.config.em_iterations):
            prob_z1, prob_z0 = self.expectation_step(dataset)
            self.maximization_step(dataset, prob_z1, prob_z0)

    def worker_accuracies(self, node_id: int, task_idx: int) -> np.ndarray:
        evidence = np.clip(
            self.alphas * (self.betas[node_id] + self.etas[task_idx]),
            -50,
            50,
        )
        accuracy = 1.0 / (1.0 + np.exp(-evidence))
        return np.clip(
            accuracy,
            self.config.min_accuracy,
            1.0 - self.config.min_accuracy,
        )
