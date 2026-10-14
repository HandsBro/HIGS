import json
from pathlib import Path
from typing import Any, Sequence

from .models import CategoryNode, TaskRecord, WorkerSpec
from .prompts import WORKER_ROLE_INSTRUCTIONS
from .taxonomy import Taxonomy


def load_taxonomy(path: Path) -> Taxonomy:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    raw_nodes = raw.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("taxonomy.json must contain a non-empty 'nodes' list")
    expected_ids = list(range(len(raw_nodes)))
    ids = [node.get("id") for node in raw_nodes]
    if ids != expected_ids:
        raise ValueError("Taxonomy node IDs must be contiguous and zero-based")
    nodes = [
        CategoryNode(
            id=int(node["id"]),
            name=str(node["name"]),
            path=str(node.get("path", node["name"])),
            description=str(node.get("description", "")),
            children=tuple(int(child) for child in node.get("children", [])),
            inclusion_rules=tuple(
                str(rule) for rule in node.get("inclusion_rules", [])
            ),
            exclusion_rules=tuple(
                str(rule) for rule in node.get("exclusion_rules", [])
            ),
        )
        for node in raw_nodes
    ]
    all_children = [child for node in nodes for child in node.children]
    if any(child < 0 or child >= len(nodes) for child in all_children):
        raise ValueError("Taxonomy contains an out-of-range child ID")
    if len(all_children) != len(set(all_children)):
        raise ValueError("Every non-root taxonomy node must have exactly one parent")
    taxonomy = Taxonomy(nodes, int(raw.get("root_id", 0)))
    if any(depth < 0 for depth in taxonomy.depth):
        raise ValueError("Every taxonomy node must be reachable from the root")
    return taxonomy


def load_tasks(path: Path, taxonomy: Taxonomy) -> list[TaskRecord]:
    tasks = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = str(record["id"])
            if task_id in seen_ids:
                raise ValueError(
                    f"Duplicate task ID {task_id!r} on line {line_number}"
                )
            seen_ids.add(task_id)
            gold_path = record.get("gold_path")
            gold = record.get("gold_leaf_id", record.get("gold_label"))
            if gold_path is not None:
                gold_path = str(gold_path)
                if gold_path not in taxonomy.path_to_id:
                    raise ValueError(
                        f"Task {task_id} gold_path is not in the taxonomy: "
                        f"{gold_path!r}"
                    )
                resolved_gold = taxonomy.path_to_id[gold_path]
                if gold is not None and int(gold) != resolved_gold:
                    raise ValueError(
                        f"Task {task_id} has conflicting gold_path and gold node ID"
                    )
                gold = resolved_gold
            elif gold is not None:
                gold = int(gold)
            if gold is not None and gold not in taxonomy.leaf_ids:
                raise ValueError(
                    f"Task {task_id} gold_label must be a leaf node, got {gold}"
                )
            difficulty = record.get("task_difficulty")
            if difficulty is not None and difficulty not in {
                "easy",
                "medium",
                "hard",
            }:
                raise ValueError(
                    f"Task {task_id} has invalid task_difficulty {difficulty!r}"
                )
            tasks.append(
                TaskRecord(
                    id=task_id,
                    title=str(record["title"]),
                    description=str(record["description"]),
                    bullet_points=tuple(
                        str(point) for point in record.get("bullet_points", [])
                    ),
                    specs={
                        str(key): str(value)
                        for key, value in record.get("specs", {}).items()
                    },
                    gold_label=gold,
                    task_difficulty=difficulty,
                    ambiguity_tags=tuple(
                        str(tag) for tag in record.get("ambiguity_tags", [])
                    ),
                )
            )
    if not tasks:
        raise ValueError("Input JSONL contains no tasks")
    return tasks


def load_workers(path: Path) -> list[WorkerSpec]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    entries = raw.get("workers", [])
    if not isinstance(entries, list):
        raise ValueError("workers.json field 'workers' must be a list")
    if len(entries) != 5:
        raise ValueError(
            "This case study requires exactly five LLM workers: "
            "three normal, one spammer, and one adversarial worker"
        )
    legacy_level_to_role = {
        "high": "normal",
        "medium": "spammer",
        "low": "adversarial",
    }
    workers = []
    for index, original_entry in enumerate(entries):
        if not isinstance(original_entry, dict):
            raise ValueError(f"Worker entry {index} must be a JSON object")
        entry = dict(original_entry)
        legacy_level = entry.pop("level", None)
        if "role" not in entry and legacy_level is not None:
            try:
                entry["role"] = legacy_level_to_role[str(legacy_level)]
            except KeyError as exc:
                raise ValueError(
                    f"Worker entry {index} has unsupported legacy level "
                    f"{legacy_level!r}"
                ) from exc
        elif "role" in entry and legacy_level is not None:
            mapped_role = legacy_level_to_role.get(str(legacy_level), legacy_level)
            if entry["role"] != mapped_role:
                raise ValueError(
                    f"Worker entry {index} has conflicting role and legacy level"
                )
        try:
            workers.append(WorkerSpec(**entry))
        except TypeError as exc:
            raise ValueError(f"Invalid worker entry {index}: {exc}") from exc
    if [worker.id for worker in workers] != list(range(5)):
        raise ValueError("Worker IDs must be exactly [0, 1, 2, 3, 4]")
    unknown_roles = {worker.role for worker in workers} - set(
        WORKER_ROLE_INSTRUCTIONS
    )
    if unknown_roles:
        raise ValueError(f"Unsupported worker roles: {sorted(unknown_roles)}")
    role_counts = {
        role: sum(worker.role == role for worker in workers)
        for role in WORKER_ROLE_INSTRUCTIONS
    }
    if role_counts != {"normal": 3, "spammer": 1, "adversarial": 1}:
        raise ValueError(
            "Worker roles must contain exactly three normal, one spammer, "
            "and one adversarial worker"
        )
    return workers


def optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
