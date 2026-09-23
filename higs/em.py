import math
import random

import numpy as np
import torch
import torch.nn.functional as functional

from .config import ExperimentConfig
from .models import Label, ObservationDataset
from .state import ExperimentState


class EMEstimator:
    def __init__(self, config: ExperimentConfig, state: ExperimentState) -> None:
        self.config = config
        self.state = state

    def add_observation(
        self,
        data: ObservationDataset,
        node: int,
        target: int,
        task_idx: int,
        true_answer: bool,
        is_gold: bool = False,
    ) -> int:
        state = self.state
        config = self.config
        state.total_observations += 1
        data.prior_z1 = 0.5
        image_idx = data.next_image_idx
        if state.total_observations <= config.em_batch_size:
            data.image_ids.append(node)
        else:
            data.image_ids[image_idx] = node
        data.num_labelers = config.workers
        data.num_labels += config.workers
        window_size = min(state.total_observations, config.em_batch_size)
        data.prob_z1 = np.full(window_size, data.prior_z1)
        data.prob_z0 = 1 - data.prob_z1
        data.gold_image_indices.discard(image_idx)
        if is_gold:
            data.gold_image_indices.add(image_idx)
        for worker_id in range(config.workers):
            exponent = -state.alphas_gt[worker_id] * (
                state.betas_gt[node] + state.etas_gt[task_idx]
            )
            exponent = np.clip(exponent, -50, 50)
            accuracy = 1 / (1 + np.exp(exponent))
            is_correct = random.uniform(0, 1) <= accuracy
            answer = int(true_answer) if is_correct else int(not true_answer)
            alpha = state.alphas_gt[worker_id]
            effort = alpha**2 / (alpha**2 + config.effort_gamma) ** 2
            mean = math.log(config.base_response_time) + (
                config.response_time_scale * effort
            ) / (
                state.betas_gt[node]
                + state.etas_gt[task_idx]
                + config.epsilon
            )
            response_time = math.exp(
                np.random.normal(mean, config.response_time_std)
            )
            label = Label(
                image_idx=image_idx,
                node_id=node,
                target_id=target,
                task_id=task_idx,
                labeler_id=worker_id,
                label=answer,
                response_time=response_time,
            )
            if state.total_observations <= config.em_batch_size:
                data.labels.append(label)
            else:
                data.labels[image_idx * config.workers + worker_id] = label
        data.next_image_idx = (image_idx + 1) % config.em_batch_size
        return image_idx

    def expectation_step(self, data: ObservationDataset) -> None:
        state = self.state
        config = self.config
        log_prob_z1 = np.log(data.prior_z1)
        log_prob_z0 = np.log(1 - data.prior_z1)
        window_size = min(state.total_observations, config.em_batch_size)
        evidence_z1 = np.zeros(window_size)
        evidence_z0 = np.zeros(window_size)
        for label in data.labels:
            energy = state.alphas_estimate[label.labeler_id] * (
                state.betas_estimate[label.node_id]
                + state.etas_estimate[label.task_id]
            )
            energy = np.clip(energy, -50, 50)
            if label.label == 1:
                log_p_answer_z1 = -np.log1p(np.exp(-energy))
                log_p_answer_z0 = -np.log1p(np.exp(energy))
            else:
                log_p_answer_z1 = -np.log1p(np.exp(energy))
                log_p_answer_z0 = -np.log1p(np.exp(-energy))
            evidence_z1[label.image_idx] += log_p_answer_z1
            evidence_z0[label.image_idx] += log_p_answer_z0
        log_prob_z1 += evidence_z1
        log_prob_z0 += evidence_z0
        maximum = np.maximum(log_prob_z1, log_prob_z0)
        prob_z1 = np.exp(log_prob_z1 - maximum)
        prob_z0 = np.exp(log_prob_z0 - maximum)
        total = prob_z1 + prob_z0
        data.prob_z1 = prob_z1 / total
        data.prob_z0 = prob_z0 / total
        for image_idx in data.gold_image_indices:
            if image_idx < len(data.prob_z1):
                data.prob_z1[image_idx] = 1.0
                data.prob_z0[image_idx] = 0.0

    def maximization_step(self, data: ObservationDataset) -> None:
        state = self.state
        config = self.config
        device = state.device
        alpha_tensor = torch.tensor(
            state.alphas_estimate, dtype=torch.float64, device=device
        ).requires_grad_()
        log_beta_tensor = torch.tensor(
            np.log(state.betas_estimate), dtype=torch.float64, device=device
        ).requires_grad_()
        log_eta_tensor = torch.tensor(
            np.log(state.etas_estimate), dtype=torch.float64, device=device
        ).requires_grad_()
        optimizer = torch.optim.Adam(
            [alpha_tensor, log_beta_tensor, log_eta_tensor],
            lr=config.adam_learning_rate,
        )
        worker_indices = torch.tensor(
            [label.labeler_id for label in data.labels],
            dtype=torch.long,
            device=device,
        )
        node_indices = torch.tensor(
            [label.node_id for label in data.labels],
            dtype=torch.long,
            device=device,
        )
        task_indices = torch.tensor(
            [label.task_id for label in data.labels],
            dtype=torch.long,
            device=device,
        )
        answers = torch.tensor(
            [label.label for label in data.labels],
            dtype=torch.float64,
            device=device,
        )
        response_times = torch.tensor(
            [label.response_time for label in data.labels],
            dtype=torch.float64,
            device=device,
        )
        image_indices = torch.tensor(
            [label.image_idx for label in data.labels],
            dtype=torch.long,
            device=device,
        )
        prob_z1 = torch.tensor(data.prob_z1, dtype=torch.float64, device=device)
        prob_z0 = torch.tensor(data.prob_z0, dtype=torch.float64, device=device)
        gold_mask = torch.zeros(len(data.prob_z1), dtype=torch.bool, device=device)
        for image_idx in data.gold_image_indices:
            if image_idx < len(gold_mask):
                gold_mask[image_idx] = True
        for _ in range(config.adam_iterations):
            optimizer.zero_grad()
            posterior_z1 = prob_z1[image_indices]
            posterior_z0 = prob_z0[image_indices]
            alpha = alpha_tensor[worker_indices]
            beta = torch.exp(log_beta_tensor[node_indices])
            eta = torch.exp(log_eta_tensor[task_indices])
            energy = torch.clamp(alpha * (beta + eta), -50.0, 50.0)
            log_sigmoid = -functional.softplus(-energy)
            log_one_minus_sigmoid = -functional.softplus(energy)
            likelihood_z1 = (
                answers * log_sigmoid
                + (1 - answers) * log_one_minus_sigmoid
            )
            likelihood_z0 = (
                (1 - answers) * log_sigmoid
                + answers * log_one_minus_sigmoid
            )
            label_weight = torch.where(
                gold_mask[image_indices], config.gold_label_weight, 1.0
            )
            answer_loss = -(
                label_weight
                * (
                    posterior_z1 * likelihood_z1
                    + posterior_z0 * likelihood_z0
                )
            ).sum()
            effort = alpha**2 / (alpha**2 + config.effort_gamma) ** 2
            mean = math.log(config.base_response_time) + (
                config.response_time_scale * effort
            ) / (beta + eta + config.epsilon)
            time_loss = (
                (torch.log(response_times) - mean) ** 2
                / (2 * config.response_time_std**2)
            ).sum()
            alpha_regularization = 0.5 * torch.sum(
                (alpha_tensor - config.alpha_prior_mean) ** 2
            )
            beta_regularization = 0.5 * torch.sum(
                (log_beta_tensor - math.log(config.beta_prior_mean)) ** 2
            )
            eta_regularization = 0.5 * torch.sum(log_eta_tensor**2)
            loss = (
                answer_loss
                + config.time_weight * time_loss
                + alpha_regularization
                + beta_regularization
                + eta_regularization
            )
            loss.backward()
            optimizer.step()
        state.alphas_estimate[:] = alpha_tensor.detach().cpu().numpy()
        state.betas_estimate[:] = torch.exp(log_beta_tensor).detach().cpu().numpy()
        state.etas_estimate[:] = torch.exp(log_eta_tensor).detach().cpu().numpy()

    def fit(self, data: ObservationDataset) -> None:
        for _ in range(self.config.em_iterations):
            self.expectation_step(data)
            self.maximization_step(data)
