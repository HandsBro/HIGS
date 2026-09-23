import numpy as np

from .algorithm import HIGS
from .config import ExperimentConfig
from .io import load_experiment_data
from .models import ObservationDataset
from .state import ExperimentState
from .tree import Hierarchy


def run_experiment(config: ExperimentConfig) -> None:
    config.validate()
    hierarchy_data, test_set = load_experiment_data(
        config.hierarchy_path,
        config.test_set_path,
    )
    hierarchy = Hierarchy(hierarchy_data)
    state = ExperimentState.create(
        config,
        hierarchy.node_count,
        len(test_set),
    )
    data = ObservationDataset()
    algorithm = HIGS(config, state, hierarchy)
    print(f"Current computation device: {state.device}")
    print(f"Time Loss: {config.time_weight}")
    print(f"Generated Anchor Pool of size {len(algorithm.anchor_nodes)}")
    print(f"dataset:{config.dataset_name}, threshold:{config.threshold * 100:g}.")
    for _ in range(config.num_batches):
        task_costs = []
        selection_times = []
        em_times = []
        wrong_answers = 0
        for task_idx, target in enumerate(test_set[: config.max_tasks]):
            cost, result, selection_time, em_time = algorithm.infer(
                data, target, task_idx
            )
            task_costs.append(cost)
            selection_times.append(selection_time)
            em_times.append(em_time)
            wrong_answers += int(target != result)
            task_number = task_idx + 1
            print(task_number, target, result)
            print(
                "Alpha MAE: "
                f"{np.mean(np.abs(state.alphas_gt - state.alphas_estimate))}"
            )
            old_beta_errors = [
                abs(state.betas_prior[index] - state.betas_gt[index])
                for index in state.beta_inference_ids
            ]
            new_beta_errors = [
                abs(state.betas_estimate[index] - state.betas_gt[index])
                for index in state.beta_inference_ids
            ]
            print(
                f"Beta MAE: {np.mean(new_beta_errors)}"
            )
            old_eta_errors = [
                abs(state.etas_prior[index] - state.etas_gt[index])
                for index in state.eta_inference_ids
            ]
            new_eta_errors = [
                abs(state.etas_estimate[index] - state.etas_gt[index])
                for index in state.eta_inference_ids
            ]
            print(
                f"Eta MAE: {np.mean(new_eta_errors)}"
            )
            print(
                "total task:",
                task_number,
                " wrong answers:",
                wrong_answers,
                " asking rounds:",
                np.mean(task_costs),
                " costs:",
                np.mean(task_costs) * config.workers,
                " sel time(s):",
                np.mean(selection_times),
                " em time(s):",
                np.mean(em_times),
            )
    print("=========")
    print(
        "Alpha MAE: "
        f"{np.mean(np.abs(state.alphas_gt - state.alphas_estimate))}"
    )
