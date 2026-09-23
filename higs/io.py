import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_experiment_data(
    hierarchy_path: Path,
    test_set_path: Path,
) -> tuple[list[list[int]], list[int]]:
    hierarchy = load_json(hierarchy_path)
    test_set = load_json(test_set_path)
    if not isinstance(hierarchy, list) or not hierarchy:
        raise ValueError("hierarchy must be a non-empty JSON list")
    if not isinstance(test_set, list):
        raise ValueError("test_set must be a JSON list")
    node_count = len(hierarchy)
    if any(not isinstance(children, list) for children in hierarchy):
        raise ValueError("each hierarchy entry must be a list of child node IDs")
    if any(
        not isinstance(child, int) or child < 0 or child >= node_count
        for children in hierarchy
        for child in children
    ):
        raise ValueError("hierarchy contains an invalid child node ID")
    if any(
        not isinstance(target, int) or target < 0 or target >= node_count
        for target in test_set
    ):
        raise ValueError("test_set contains an invalid target node ID")
    return hierarchy, test_set
