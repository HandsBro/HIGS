import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import HIGSConfig, PROJECT_ROOT
from .estimation import require_torch
from .io import load_tasks, load_taxonomy, load_workers, write_json, write_jsonl
from .oracle import LangChainOracle
from .query_log import QueryLog
from .reporting import build_summary
from .study import HIGSStudy


@dataclass(frozen=True)
class RunOptions:
    taxonomy_path: Path
    input_path: Path
    workers_path: Path
    output_path: Path
    summary_output_path: Path
    query_log_path: Path
    gpu_id: int = 0
    max_tasks: int | None = None
    replay_only: bool = False
    sequential_workers: bool = False
    validate_only: bool = False


def load_environment() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass


def run_experiment(config: HIGSConfig, options: RunOptions) -> None:
    load_environment()
    random.seed(config.seed)
    np.random.seed(config.seed)
    taxonomy = load_taxonomy(options.taxonomy_path)
    tasks = load_tasks(options.input_path, taxonomy)
    worker_specs = load_workers(options.workers_path)
    config.validate(taxonomy.n)
    if options.max_tasks is not None:
        if options.max_tasks <= 0:
            raise ValueError("max_tasks must be positive")
        tasks = tasks[: options.max_tasks]
    if options.validate_only:
        configured = {
            spec.name: bool(os.getenv(spec.model_env, "").strip())
            for spec in worker_specs
        }
        print(
            json.dumps(
                {
                    "status": "valid",
                    "taxonomy_nodes": taxonomy.n,
                    "leaf_labels": len(taxonomy.leaf_ids),
                    "tasks": len(tasks),
                    "model_environment_configured": configured,
                    "embedding_model_environment_configured": bool(
                        os.getenv("HIGS_LLM_EMBEDDING_MODEL", "").strip()
                    ),
                    "sibling_top_k": config.sibling_top_k,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    torch = require_torch()
    torch.manual_seed(config.seed)
    query_log = QueryLog(options.query_log_path)
    oracle = LangChainOracle(
        worker_specs,
        taxonomy,
        query_log,
        sibling_top_k=config.sibling_top_k,
        replay_only=options.replay_only,
        parallel=not options.sequential_workers,
    )
    device = torch.device(
        f"cuda:{options.gpu_id}" if torch.cuda.is_available() else "cpu"
    )
    study = HIGSStudy(
        taxonomy,
        tasks,
        worker_specs,
        oracle,
        config,
        device,
    )
    print(
        f"device={device}; tasks={len(tasks)}; leaves={len(taxonomy.leaf_ids)}; "
        f"time_weight={config.time_weight}; "
        f"sibling_top_k={config.sibling_top_k}; "
        f"oracle_mode={'replay' if options.replay_only else 'fresh'}"
    )
    results = []
    for task_idx, task in enumerate(tasks):
        result = study.label_task(task_idx)
        results.append(result)
        write_jsonl(options.output_path, results)
        correctness = (
            f" correct={result['correct']}"
            if result["correct"] is not None
            else ""
        )
        print(
            f"[{task_idx + 1}/{len(tasks)}] {task.id}: "
            f"{result['predicted_name']} p={result['posterior']:.3f} "
            f"queries={result['query_rounds']}{correctness}"
        )
    summary = build_summary(
        results,
        study,
        tasks,
        worker_specs,
        oracle,
        config,
        options.replay_only,
        options.output_path,
        options.summary_output_path,
        options.query_log_path,
    )
    write_json(options.summary_output_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
