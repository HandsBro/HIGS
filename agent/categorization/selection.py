import math
from typing import Sequence

import numpy as np

from .config import EPSILON
from .taxonomy import Taxonomy


def binary_entropy(probability: float) -> float:
    probability = min(max(float(probability), EPSILON), 1.0 - EPSILON)
    return -probability * math.log(probability) - (
        1.0 - probability
    ) * math.log(1.0 - probability)


def majority_vote_probability(accuracies: Sequence[float]) -> float:
    distribution = np.array([1.0])
    for accuracy in accuracies:
        next_distribution = np.zeros(len(distribution) + 1)
        next_distribution[:-1] += distribution * (1.0 - accuracy)
        next_distribution[1:] += distribution * accuracy
        distribution = next_distribution
    majority = len(accuracies) // 2 + 1
    return float(distribution[majority:].sum())


def build_k_separator_anchors(taxonomy: Taxonomy, count: int) -> list[int]:
    if count <= 0:
        return []
    count = min(count, taxonomy.n)
    adjacency = [set(children) for children in taxonomy.children]
    for parent, children in enumerate(taxonomy.children):
        for child in children:
            adjacency[child].add(parent)

    def part_root(component: set[int]) -> int:
        return min(component, key=lambda node: (taxonomy.depth[node], node))

    def split_component(
        component: set[int],
        parts: int,
    ) -> tuple[tuple[set[int], int], tuple[set[int], int]] | None:
        size = len(component)
        parts = min(parts, size)
        if parts <= 1 or size <= 1:
            return None
        root = part_root(component)
        parent = {root: -1}
        children = {node: [] for node in component}
        order = [root]
        for node in order:
            for neighbor in adjacency[node]:
                if neighbor in component and neighbor not in parent:
                    parent[neighbor] = node
                    children[node].append(neighbor)
                    order.append(neighbor)
        sizes = {node: 1 for node in component}
        for node in reversed(order):
            for child in children[node]:
                sizes[node] += sizes[child]
        best: tuple[tuple[float, float, int, int], int, int] | None = None
        for node in order:
            if parent[node] == -1:
                continue
            side_a = sizes[node]
            side_b = size - side_a
            lower = max(1, parts - side_b)
            upper = min(side_a, parts - 1)
            if lower > upper:
                continue
            parts_a = max(lower, min(upper, round(parts * side_a / size)))
            parts_b = parts - parts_a
            score = (
                max(side_a / parts_a, side_b / parts_b),
                abs(side_a / parts_a - side_b / parts_b),
                max(side_a, side_b),
                min(node, parent[node]),
            )
            if best is None or score < best[0]:
                best = (score, node, parts_a)
        if best is None:
            return None
        _, cut_node, parts_a = best
        side_a: set[int] = set()
        stack = [cut_node]
        while stack:
            node = stack.pop()
            side_a.add(node)
            stack.extend(children[node])
        return (side_a, parts_a), (component - side_a, parts - parts_a)

    pending = [(set(range(taxonomy.n)), count)]
    roots = []
    while pending:
        component, parts = pending.pop()
        parts = min(parts, len(component))
        if parts <= 1 or len(component) <= 1:
            roots.append(part_root(component))
            continue
        split = split_component(component, parts)
        if split is None:
            roots.append(part_root(component))
            continue
        pending.extend(reversed(split))
    return sorted(roots, key=lambda node: (taxonomy.depth[node], node))
