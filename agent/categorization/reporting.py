from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import HIGSConfig
from .models import TaskRecord, WorkerSpec
from .oracle import LangChainOracle
from .study import HIGSStudy


def build_summary(
    results: list[dict[str, Any]],
    study: HIGSStudy,
    tasks: Sequence[TaskRecord],
    worker_specs: Sequence[WorkerSpec],
    oracle: LangChainOracle,
    config: HIGSConfig,
    replay_only: bool,
    output_path: Path,
    summary_path: Path,
    query_log_path: Path,
) -> dict[str, Any]:
    evaluated = [result for result in results if result["correct"] is not None]
    worker_correct: dict[str, list[bool]] = {
        spec.name: [] for spec in worker_specs
    }
    worker_confusion: dict[str, dict[str, int]] = {
        spec.name: {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        for spec in worker_specs
    }
    task_correct_by_difficulty: dict[str, list[bool]] = {}
    for result in evaluated:
        difficulty = result["task_difficulty"] or "unspecified"
        task_correct_by_difficulty.setdefault(difficulty, []).append(
            bool(result["correct"])
        )
        for entry in result["trace"]:
            if entry["is_gold"]:
                continue
            truth = int(entry["gold_membership"])
            for answer in entry["answers"]:
                correct = bool(answer["correct"])
                worker_name = answer["worker_name"]
                predicted = int(answer["answer"])
                worker_correct[worker_name].append(correct)
                if truth == 1 and predicted == 1:
                    worker_confusion[worker_name]["tp"] += 1
                elif truth == 0 and predicted == 0:
                    worker_confusion[worker_name]["tn"] += 1
                elif truth == 0 and predicted == 1:
                    worker_confusion[worker_name]["fp"] += 1
                else:
                    worker_confusion[worker_name]["fn"] += 1
    worker_diagnostics = {}
    for name, counts in worker_confusion.items():
        positive_total = counts["tp"] + counts["fn"]
        negative_total = counts["tn"] + counts["fp"]
        total = positive_total + negative_total
        true_positive_rate = (
            counts["tp"] / positive_total if positive_total else None
        )
        true_negative_rate = (
            counts["tn"] / negative_total if negative_total else None
        )
        balanced_accuracy = (
            (true_positive_rate + true_negative_rate) / 2
            if true_positive_rate is not None
            and true_negative_rate is not None
            else None
        )
        worker_diagnostics[name] = {
            **counts,
            "query_count": total,
            "positive_answer_rate": (
                (counts["tp"] + counts["fp"]) / total if total else None
            ),
            "true_positive_rate": true_positive_rate,
            "true_negative_rate": true_negative_rate,
            "balanced_accuracy": balanced_accuracy,
        }
    queried_nodes = [
        node_id
        for node_id, covered_tasks in enumerate(study.node_task_coverage)
        if covered_tasks and node_id != study.taxonomy.root_id
    ]
    hardest_nodes = sorted(
        queried_nodes,
        key=lambda node_id: study.betas[node_id],
    )[:20]
    hardest_node_ranking = [
        {
            "rank": rank,
            "node_id": node_id,
            "node_name": study.taxonomy.nodes[node_id].name,
            "node_path": study.taxonomy.nodes[node_id].path,
            "beta": float(study.betas[node_id]),
            "queried_task_count": len(study.node_task_coverage[node_id]),
        }
        for rank, node_id in enumerate(hardest_nodes, start=1)
    ]
    result_by_task_id = {result["task_id"]: result for result in results}
    task_order = sorted(range(len(tasks)), key=lambda task_idx: study.etas[task_idx])
    learned_task_difficulty_ranking = [
        {
            "rank": rank,
            "task_index": task_idx,
            "task_id": tasks[task_idx].id,
            "title": tasks[task_idx].title,
            "eta": float(study.etas[task_idx]),
            "designed_task_difficulty": tasks[task_idx].task_difficulty,
            "correct": result_by_task_id[tasks[task_idx].id]["correct"],
            "query_rounds": result_by_task_id[tasks[task_idx].id][
                "query_rounds"
            ],
        }
        for rank, task_idx in enumerate(task_order, start=1)
    ]
    return {
        "tasks": len(results),
        "evaluated_tasks": len(evaluated),
        "accuracy": (
            sum(bool(result["correct"]) for result in evaluated) / len(evaluated)
            if evaluated
            else None
        ),
        "accuracy_by_task_difficulty": {
            difficulty: sum(values) / len(values)
            for difficulty, values in sorted(task_correct_by_difficulty.items())
        },
        "mean_query_rounds": float(
            np.mean([result["query_rounds"] for result in results])
        ),
        "new_llm_calls": sum(result["new_llm_calls"] for result in results),
        "observed_worker_binary_accuracy": {
            name: (sum(values) / len(values) if values else None)
            for name, values in worker_correct.items()
        },
        "worker_binary_diagnostics": worker_diagnostics,
        "hardest_20_queried_nodes_by_beta": hardest_node_ranking,
        "learned_task_difficulty_ranking_by_eta": (
            learned_task_difficulty_ranking
        ),
        "worker_alpha_estimates": results[-1]["worker_alpha_estimates"],
        "oracle_answer_mode": "replay" if replay_only else "fresh",
        "sibling_top_k": config.sibling_top_k,
        "embedding_model": oracle.embedding_model_name or None,
        "embedding_method_calls": oracle.embedding_method_calls,
        "embedded_text_count": oracle.embedded_text_count,
        "output": str(output_path),
        "summary_output": str(summary_path),
        "query_log": str(query_log_path),
    }
