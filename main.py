import argparse
from dataclasses import replace
from pathlib import Path

from higs.config import ExperimentConfig
from higs.runner import run_experiment


def parse_args() -> argparse.Namespace:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Run the HIGS experiment")
    parser.add_argument("--hierarchy", type=Path, default=defaults.hierarchy_path)
    parser.add_argument("--test-set", type=Path, default=defaults.test_set_path)
    parser.add_argument("--gpu-id", type=int, default=defaults.gpu_id)
    parser.add_argument("--workers", type=int, default=defaults.workers)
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
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--num-batches", type=int, default=defaults.num_batches)
    parser.add_argument("--max-tasks", type=int, default=defaults.max_tasks)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = replace(
        ExperimentConfig(),
        hierarchy_path=args.hierarchy,
        test_set_path=args.test_set,
        gpu_id=args.gpu_id,
        workers=args.workers,
        shared_anchor_count=args.shared_anchor_count,
        anchor_pool_size=args.anchor_pool_size,
        threshold=args.threshold,
        num_batches=args.num_batches,
        max_tasks=args.max_tasks,
    )
    run_experiment(config)


if __name__ == "__main__":
    main()
