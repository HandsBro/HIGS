import math
from dataclasses import asdict
from typing import Any, Sequence

import numpy as np

from .config import EPSILON, HIGSConfig
from .estimation import ParameterEstimator
from .models import (
    ObservationDataset,
    ObservationGroup,
    TaskRecord,
    WorkerAnswer,
    WorkerSpec,
)
from .oracle import LangChainOracle
from .selection import (
    binary_entropy,
    build_k_separator_anchors,
    majority_vote_probability,
)
from .taxonomy import Taxonomy


class HIGSStudy:
    def __init__(
        self,
        taxonomy: Taxonomy,
        tasks: Sequence[TaskRecord],
        worker_specs: Sequence[WorkerSpec],
        oracle: LangChainOracle,
        config: HIGSConfig,
        device: Any,
    ) -> None:
        self.taxonomy = taxonomy
        self.tasks = list(tasks)
        self.worker_specs = list(worker_specs)
        self.oracle = oracle
        self.config = config
        self.dataset = ObservationDataset(len(worker_specs), config.em_window)
        self.estimator = ParameterEstimator(
            len(worker_specs),
            taxonomy.n,
            len(tasks),
            config,
            device,
        )
        self.node_task_coverage = [set() for _ in range(taxonomy.n)]
        self.anchor_pool = build_k_separator_anchors(
            taxonomy,
            min(config.anchor_pool_size, taxonomy.n),
        )

    @property
    def alphas(self) -> np.ndarray:
        return self.estimator.alphas

    @property
    def betas(self) -> np.ndarray:
        return self.estimator.betas

    @property
    def etas(self) -> np.ndarray:
        return self.estimator.etas

    def add_query(
        self,
        task_idx: int,
        node_id: int,
        is_gold: bool = False,
    ) -> ObservationGroup:
        task = self.tasks[task_idx]
        query_occurrence, sibling_context, answers = self.oracle.query(
            task,
            node_id,
        )
        group = ObservationGroup(
            task_idx=task_idx,
            task_id=task.id,
            node_id=node_id,
            query_occurrence=query_occurrence,
            sibling_context=sibling_context,
            answers=answers,
            is_gold=is_gold,
        )
        self.dataset.add(group)
        self.node_task_coverage[node_id].add(task_idx)
        return group

    def update_probability(
        self,
        probabilities: np.ndarray,
        node_id: int,
        task_idx: int,
        answers: Sequence[WorkerAnswer],
    ) -> np.ndarray:
        accuracies = self.estimator.worker_accuracies(node_id, task_idx)
        updated = probabilities.copy()
        for candidate in self.taxonomy.leaf_ids:
            truth = int(self.taxonomy.contains_leaf(node_id, candidate))
            likelihood = 1.0
            for answer in answers:
                accuracy = accuracies[answer.worker_id]
                likelihood *= (
                    accuracy if answer.answer == truth else 1.0 - accuracy
                )
            updated[candidate] *= likelihood
        total = float(updated.sum())
        if not math.isfinite(total) or total <= 0:
            raise RuntimeError(
                "Candidate posterior collapsed to zero or a non-finite value"
            )
        return updated / total

    def query_information_gain(
        self,
        subtree_mass: float,
        node_id: int,
        task_idx: int,
    ) -> float:
        accuracies = self.estimator.worker_accuracies(node_id, task_idx)
        majority_accuracy = majority_vote_probability(accuracies)
        yes_probability = (
            subtree_mass * majority_accuracy
            + (1.0 - subtree_mass) * (1.0 - majority_accuracy)
        )
        return binary_entropy(yes_probability) - binary_entropy(majority_accuracy)

    def select_node(
        self,
        probabilities: np.ndarray,
        task_idx: int,
    ) -> int | None:
        best_node = None
        best_score = -math.inf
        subtree_masses = self.taxonomy.subtree_probability_masses(probabilities)
        for node_id in range(self.taxonomy.n):
            if node_id == self.taxonomy.root_id:
                continue
            subtree_mass = float(subtree_masses[node_id])
            if subtree_mass <= EPSILON or subtree_mass >= 1.0 - EPSILON:
                continue
            score = self.query_information_gain(subtree_mass, node_id, task_idx)
            score += self.config.coverage_bonus_weight / math.sqrt(
                1 + len(self.node_task_coverage[node_id])
            )
            if score > best_score:
                best_score = score
                best_node = node_id
        return best_node

    def anchors_for_task(self, task_idx: int) -> list[int]:
        pool = [
            node for node in self.anchor_pool if node != self.taxonomy.root_id
        ]
        if not pool or self.config.shared_anchor_count == 0:
            return []
        anchors = []
        start = task_idx * self.config.shared_anchor_count
        for offset in range(len(pool)):
            candidate = pool[(start + offset) % len(pool)]
            if candidate not in anchors:
                anchors.append(candidate)
            if len(anchors) == self.config.shared_anchor_count:
                break
        return anchors

    def label_task(self, task_idx: int) -> dict[str, Any]:
        task = self.tasks[task_idx]
        probabilities = np.zeros(self.taxonomy.n, dtype=np.float64)
        probabilities[self.taxonomy.leaf_ids] = (
            1.0 / len(self.taxonomy.leaf_ids)
        )
        query_trace: list[dict[str, Any]] = []
        warmup: list[tuple[int, bool]] = []
        if not self.dataset.groups:
            warmup.append((self.taxonomy.root_id, True))
        warmup.extend(
            (node_id, False) for node_id in self.anchors_for_task(task_idx)
        )
        warmup_groups = []
        for node_id, is_gold in warmup:
            warmup_groups.append(
                self.add_query(task_idx, node_id, is_gold=is_gold)
            )
        if warmup_groups:
            self.estimator.fit(self.dataset)
            for group in warmup_groups:
                if not group.is_gold:
                    probabilities = self.update_probability(
                        probabilities,
                        group.node_id,
                        task_idx,
                        group.answers,
                    )
                query_trace.append(self.trace_entry(group, probabilities))
        while (
            float(probabilities.max()) < self.config.threshold
            and sum(not entry["is_gold"] for entry in query_trace)
            < self.config.max_query_rounds
        ):
            node_id = self.select_node(probabilities, task_idx)
            if node_id is None:
                break
            group = self.add_query(task_idx, node_id)
            self.estimator.fit(self.dataset)
            probabilities = self.update_probability(
                probabilities,
                node_id,
                task_idx,
                group.answers,
            )
            query_trace.append(self.trace_entry(group, probabilities))
        prediction = max(
            self.taxonomy.leaf_ids,
            key=lambda leaf: probabilities[leaf],
        )
        if task.gold_label is not None:
            for entry in query_trace:
                truth = int(
                    self.taxonomy.contains_leaf(
                        entry["node_id"],
                        task.gold_label,
                    )
                )
                entry["gold_membership"] = truth
                for answer in entry["answers"]:
                    answer["correct"] = answer["answer"] == truth
        non_gold_queries = [
            entry for entry in query_trace if not entry["is_gold"]
        ]
        all_answers = [
            answer
            for group in self.dataset.groups
            for answer in group.answers
        ]
        task_answers = [
            answer
            for group in self.dataset.groups
            if group.task_id == task.id
            for answer in group.answers
        ]
        return {
            "task_id": task.id,
            "title": task.title,
            "description": task.description,
            "task_difficulty": task.task_difficulty,
            "ambiguity_tags": list(task.ambiguity_tags),
            "predicted_label": prediction,
            "predicted_name": self.taxonomy.nodes[prediction].name,
            "predicted_path": self.taxonomy.nodes[prediction].path,
            "posterior": float(probabilities[prediction]),
            "gold_label": task.gold_label,
            "gold_name": (
                self.taxonomy.nodes[task.gold_label].name
                if task.gold_label is not None
                else None
            ),
            "gold_path": (
                self.taxonomy.nodes[task.gold_label].path
                if task.gold_label is not None
                else None
            ),
            "correct": (
                prediction == task.gold_label
                if task.gold_label is not None
                else None
            ),
            "query_rounds": len(non_gold_queries),
            "llm_calls": sum(
                len(entry["answers"]) for entry in query_trace
            ),
            "new_llm_calls": sum(
                not answer.from_cache for answer in task_answers
            ),
            "input_tokens": sum(
                answer.input_tokens or 0 for answer in task_answers
            ),
            "output_tokens": sum(
                answer.output_tokens or 0 for answer in task_answers
            ),
            "worker_alpha_estimates": {
                spec.name: float(self.alphas[spec.id])
                for spec in self.worker_specs
            },
            "total_observations_in_em_window": len(all_answers),
            "trace": query_trace,
        }

    def trace_entry(
        self,
        group: ObservationGroup,
        probabilities: np.ndarray,
    ) -> dict[str, Any]:
        node = self.taxonomy.nodes[group.node_id]
        return {
            "node_id": group.node_id,
            "node_name": node.name,
            "node_path": node.path,
            "query_occurrence": group.query_occurrence,
            "sibling_context": asdict(group.sibling_context),
            "is_gold": group.is_gold,
            "answers": [asdict(answer) for answer in group.answers],
            "top_posterior": float(probabilities.max()),
        }
