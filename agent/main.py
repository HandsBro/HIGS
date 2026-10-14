import argparse
from pathlib import Path

from categorization.config import HIGSConfig, PROJECT_ROOT
from categorization.runner import RunOptions, run_experiment


def parse_args() -> argparse.Namespace:
    defaults = HIGSConfig()
    parser = argparse.ArgumentParser(
        description="Run HIGS hierarchical categorization with five LLM workers."
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=PROJECT_ROOT / "data" / "taxonomy.json",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "products.jsonl",
    )
    parser.add_argument(
        "--workers",
        type=Path,
        default=PROJECT_ROOT / "config" / "workers.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "predictions.jsonl",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "summary.json",
    )
    parser.add_argument(
        "--query-log",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "oracle_queries.jsonl",
    )
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument(
        "--shared-anchor-count",
        type=int,
        default=defaults.shared_anchor_count,
    )
    parser.add_argument(
        "--anchor-pool-size",
        type=int,
        default=defaults.anchor_pool_size,
    )
    parser.add_argument(
        "--max-query-rounds",
        type=int,
        default=defaults.max_query_rounds,
    )
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument(
        "--em-iterations",
        type=int,
        default=defaults.em_iterations,
    )
    parser.add_argument("--adam-steps", type=int, default=defaults.adam_steps)
    parser.add_argument("--em-window", type=int, default=defaults.em_window)
    parser.add_argument(
        "--sibling-top-k",
        type=int,
        default=defaults.sibling_top_k,
    )
    parser.add_argument("--time-weight", type=float, default=defaults.time_weight)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--sequential-workers", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = HIGSConfig(
        threshold=args.threshold,
        shared_anchor_count=args.shared_anchor_count,
        anchor_pool_size=args.anchor_pool_size,
        max_query_rounds=args.max_query_rounds,
        em_iterations=args.em_iterations,
        adam_steps=args.adam_steps,
        em_window=args.em_window,
        sibling_top_k=args.sibling_top_k,
        time_weight=args.time_weight,
        seed=args.seed,
    )
    options = RunOptions(
        taxonomy_path=args.taxonomy,
        input_path=args.input,
        workers_path=args.workers,
        output_path=args.output,
        summary_output_path=args.summary_output,
        query_log_path=args.query_log,
        gpu_id=args.gpu_id,
        max_tasks=args.max_tasks,
        replay_only=args.replay_only,
        sequential_workers=args.sequential_workers,
        validate_only=args.validate_only,
    )
    run_experiment(config, options)


if __name__ == "__main__":
    main()
