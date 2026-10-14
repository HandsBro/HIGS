import hashlib
import json
from dataclasses import asdict
from typing import Sequence

import numpy as np

from .config import PROMPT_VERSION
from .models import CategoryNode, SiblingContext, TaskRecord


class Taxonomy:
    def __init__(self, nodes: Sequence[CategoryNode], root_id: int) -> None:
        self.nodes = list(nodes)
        self.root_id = root_id
        self.n = len(nodes)
        self.children = [list(node.children) for node in self.nodes]
        self.parent: list[int | None] = [None] * self.n
        for parent_id, child_ids in enumerate(self.children):
            for child_id in child_ids:
                self.parent[child_id] = parent_id
        self.reachable = [set() for _ in range(self.n)]
        self.depth = [-1] * self.n
        self.depth[root_id] = 0
        self._fill_reachable(root_id, set())
        self.leaf_ids = [node.id for node in self.nodes if not node.children]
        self.path_to_id = {node.path: node.id for node in self.nodes}
        if len(self.path_to_id) != self.n:
            raise ValueError("Taxonomy paths must be unique")

    def _fill_reachable(self, node_id: int, visiting: set[int]) -> set[int]:
        if node_id in visiting:
            raise ValueError(f"Taxonomy contains a cycle at node {node_id}")
        visiting.add(node_id)
        reachable = {node_id}
        for child in self.children[node_id]:
            self.depth[child] = self.depth[node_id] + 1
            reachable.update(self._fill_reachable(child, visiting))
        visiting.remove(node_id)
        self.reachable[node_id] = reachable
        return reachable

    def contains_leaf(self, node_id: int, leaf_id: int) -> bool:
        return leaf_id in self.reachable[node_id]

    def sibling_ids(self, node_id: int) -> list[int]:
        parent_id = self.parent[node_id]
        if parent_id is None:
            return []
        return [
            child_id
            for child_id in self.children[parent_id]
            if child_id != node_id
        ]

    def candidate_context(self, node_id: int) -> str:
        if node_id == self.root_id:
            return (
                "This candidate denotes the root node of the supplied taxonomy, "
                "not a specific merchandise leaf. Interpret membership using standard "
                "tree semantics: a node's subtree includes that node and all of its "
                "descendants. Do not reject a candidate merely because its name is "
                "broader than the product's most specific category."
            )
        return "No additional definition is supplied beyond the candidate path."

    def subtree_probability_masses(self, probabilities: np.ndarray) -> np.ndarray:
        masses = probabilities.copy()
        for node_id in sorted(
            range(self.n),
            key=self.depth.__getitem__,
            reverse=True,
        ):
            parent_id = self.parent[node_id]
            if parent_id is not None:
                masses[parent_id] += masses[node_id]
        return masses

    def query_fingerprint(
        self,
        task: TaskRecord,
        node_id: int,
        query_occurrence: int,
        role_instruction: str,
        behavior_directive: str,
        sibling_context: SiblingContext,
    ) -> str:
        node = self.nodes[node_id]
        payload = {
            "prompt_version": PROMPT_VERSION,
            "task_id": task.id,
            "query_occurrence": query_occurrence,
            "product": task.prompt_payload(),
            "role_instruction": role_instruction,
            "behavior_directive": behavior_directive,
            "node_id": node_id,
            "node_name": node.name,
            "node_path": node.path,
            "candidate_context": self.candidate_context(node_id),
            "sibling_context": asdict(sibling_context),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
