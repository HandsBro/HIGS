import math
import time
from itertools import combinations

import numpy as np

from .config import ExperimentConfig
from .em import EMEstimator
from .models import ObservationDataset
from .state import ExperimentState
from .tree import Hierarchy


class HIGS:
    def __init__(
        self,
        config: ExperimentConfig,
        state: ExperimentState,
        hierarchy: Hierarchy,
    ) -> None:
        self.config = config
        self.state = state
        self.hierarchy = hierarchy
        self.estimator = EMEstimator(config, state)
        self.anchor_nodes = hierarchy.build_separator_anchors(
            config.anchor_pool_size
        )
        self.probabilities = [1 / hierarchy.node_count] * hierarchy.node_count

    @staticmethod
    def answer_error_rate(
        error_rates: list[float],
        votes: list[int],
        final_answer: int,
        prior: float = 0.5,
    ) -> float:
        votes_given_true = 1.0
        votes_given_false = 1.0
        for error_rate, vote in zip(error_rates, votes):
            if final_answer == 1:
                votes_given_true *= 1 - error_rate if vote == 1 else error_rate
                votes_given_false *= error_rate if vote == 1 else 1 - error_rate
            else:
                votes_given_true *= 1 - error_rate if vote == 0 else error_rate
                votes_given_false *= error_rate if vote == 0 else 1 - error_rate
        evidence = votes_given_true * prior + votes_given_false * (1 - prior)
        return votes_given_false * (1 - prior) / evidence

    @staticmethod
    def majority_vote_probability(accuracies: list[float]) -> float:
        worker_count = len(accuracies)
        threshold = math.ceil(worker_count / 2)
        total_probability = 0.0
        for correct_count in range(threshold, worker_count + 1):
            for correct_workers in combinations(range(worker_count), correct_count):
                probability = 1.0
                for worker_id in range(worker_count):
                    if worker_id in correct_workers:
                        probability *= accuracies[worker_id]
                    else:
                        probability *= 1 - accuracies[worker_id]
                total_probability += probability
        return total_probability

    def select_node(self, task_idx: int, subtree_weights: list[float]) -> int:
        state = self.state
        config = self.config
        best_score = -np.inf
        selected_node = -1
        eta = state.etas_estimate[task_idx]
        entropy_errors = []
        for node in range(self.hierarchy.node_count):
            accuracies = []
            for worker_id in range(config.workers):
                exponent = -state.alphas_estimate[worker_id] * (
                    state.betas_estimate[node] + eta
                )
                exponent = np.clip(exponent, -50, 50)
                accuracies.append(1 / (1 + np.exp(exponent)))
            entropy_errors.append(1 - self.majority_vote_probability(accuracies))
        for node in range(1, self.hierarchy.node_count):
            error = np.clip(entropy_errors[node], 1e-12, 1 - 1e-12)
            weight = np.clip(subtree_weights[node], 1e-12, 1 - 1e-12)
            first = np.clip(weight - 2 * weight * error + error, 1e-12, 1.0)
            second = np.clip(
                1 + 2 * weight * error - weight - error,
                1e-12,
                1.0,
            )
            information_gain = -(
                first * np.log(first)
                + second * np.log(second)
                - error * np.log(error)
                - (1 - error) * np.log(1 - error)
            )
            coverage_bonus = config.coverage_bonus_weight / math.sqrt(
                1 + len(state.node_task_coverage[node])
            )
            score = information_gain + coverage_bonus
            if score > best_score:
                best_score = score
                selected_node = node
        return selected_node

    def update_probability(
        self,
        selected_node: int,
        answer: int,
        error_rate: float,
    ) -> None:
        for node in range(self.hierarchy.node_count):
            expected_answer = node in self.hierarchy.reachable[selected_node]
            if answer == expected_answer:
                self.probabilities[node] *= 1 - error_rate
            else:
                self.probabilities[node] *= error_rate
        total = sum(self.probabilities)
        self.probabilities = [value / total for value in self.probabilities]

    def update_probability_from_em(
        self,
        data: ObservationDataset,
        node: int,
        task_idx: int,
        image_idx: int | None = None,
    ) -> None:
        config = self.config
        state = self.state
        if image_idx is None:
            image_idx = (data.next_image_idx - 1) % config.em_batch_size
        votes = data.task_labels(image_idx)
        beta = state.betas_estimate[node]
        eta = state.etas_estimate[task_idx]
        errors = [
            1
            - 1
            / (
                1
                + np.exp(
                    -state.alphas_estimate[worker_id] * (beta + eta)
                )
            )
            for worker_id in range(config.workers)
        ]
        final_answer = int(data.prob_z1[image_idx] > 0.5)
        posterior_error = self.answer_error_rate(errors, votes, final_answer)
        posterior_error = np.clip(
            posterior_error,
            config.min_posterior_error,
            0.5 - config.min_posterior_error,
        )
        self.update_probability(node, final_answer, posterior_error)

    def bootstrap_anchors(
        self,
        data: ObservationDataset,
        anchors: list[int],
        target: int,
        task_idx: int,
        include_gold: bool,
    ) -> float:
        observations = []
        warmup_queries = []
        if include_gold:
            warmup_queries.append((0, True))
        warmup_queries.extend((anchor, False) for anchor in anchors)
        for anchor, is_gold in warmup_queries:
            self.state.beta_inference_ids.add(anchor)
            self.state.eta_inference_ids.add(task_idx)
            self.state.node_task_coverage[anchor].add(task_idx)
            true_answer = (
                True
                if is_gold
                else target in self.hierarchy.reachable[anchor]
            )
            image_idx = self.estimator.add_observation(
                data,
                anchor,
                target,
                task_idx,
                true_answer,
                is_gold=is_gold,
            )
            observations.append((anchor, image_idx, is_gold))
        start = time.perf_counter()
        self.estimator.fit(data)
        elapsed = time.perf_counter() - start
        for anchor, image_idx, is_gold in observations:
            if not is_gold:
                self.update_probability_from_em(
                    data, anchor, task_idx, image_idx
                )
        self.state.total_queries += len(observations)
        self.state.record_metrics()
        return elapsed

    def query_and_update(
        self,
        data: ObservationDataset,
        node: int,
        target: int,
        task_idx: int,
    ) -> float:
        state = self.state
        state.beta_inference_ids.add(node)
        state.eta_inference_ids.add(task_idx)
        state.node_task_coverage[node].add(task_idx)
        self.estimator.add_observation(
            data,
            node,
            target,
            task_idx,
            target in self.hierarchy.reachable[node],
        )
        start = time.perf_counter()
        self.estimator.fit(data)
        elapsed = time.perf_counter() - start
        self.update_probability_from_em(data, node, task_idx)
        state.total_queries += 1
        state.record_metrics()
        return elapsed

    def infer(
        self,
        data: ObservationDataset,
        target: int,
        task_idx: int,
    ) -> tuple[int, int, float, float]:
        config = self.config
        self.probabilities = [
            1 / self.hierarchy.node_count
            for _ in range(self.hierarchy.node_count)
        ]
        cost = 0
        selection_time = 0.0
        em_time = 0.0
        state = self.state
        state.eta_inference_ids.add(task_idx)
        anchors = []
        pool_size = len(self.anchor_nodes)
        if pool_size > 0:
            start_idx = task_idx * config.shared_anchor_count
            for offset in range(pool_size):
                anchor = self.anchor_nodes[(start_idx + offset) % pool_size]
                if anchor == 0:
                    continue
                anchors.append(anchor)
                if len(anchors) == config.shared_anchor_count:
                    break
        include_gold = state.total_observations == 0
        warmup_query_count = len(anchors) + int(include_gold)
        if config.shared_anchor_count == 0:
            warmup_query_count = 0
        if warmup_query_count:
            cost += warmup_query_count
            em_time += self.bootstrap_anchors(
                data,
                anchors,
                target,
                task_idx,
                include_gold,
            )
        maximum_probability = max(self.probabilities)
        while maximum_probability <= config.threshold:
            cost += 1
            start = time.perf_counter()
            subtree_weights = self.hierarchy.subtree_weights(self.probabilities)
            selected_node = self.select_node(task_idx, subtree_weights)
            selection_time += time.perf_counter() - start
            em_time += self.query_and_update(
                data, selected_node, target, task_idx
            )
            maximum_probability = max(self.probabilities)
            if cost >= config.max_selection:
                print("TASK TRAPPED!")
                print("======INFO======")
                print(
                    f"task_id: {task_idx}; task: {target}; "
                    f"difficulty: {state.etas_estimate[task_idx]}."
                )
                return (
                    config.max_selection,
                    self.probabilities.index(maximum_probability),
                    selection_time,
                    em_time,
                )
        self.print_parameters(data)
        return (
            cost,
            self.probabilities.index(maximum_probability),
            selection_time,
            em_time,
        )

    def print_parameters(self, data: ObservationDataset) -> None:
        print(f"labelers: {data.num_labelers}, tasks: {data.next_image_idx}.")
        print("\nFinal Parameters:")
        for worker_id, alpha in enumerate(self.state.alphas_estimate):
            print(
                f" Alpha[{worker_id}] = {alpha:.4f}; "
                f"GT: {self.state.alphas_gt[worker_id]}"
            )
