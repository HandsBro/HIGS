# HIGS

This repository contains two implementations of HIGS:

1. **Core HIGS experiment**: noisy workers, response-time-aware EM estimation, shared anchors, and information-gain query selection.
2. **Multi-Agent Product Categorization**: Amazon product categorization with HIGS.

The agent framework is located in ./agent, and please refer to its README.

## Requirements

- $\geq$ Python 3.10
- $\geq$ NumPy 1.24
- $\geq$ PyTorch 2.0

The experiment can run on either CPU or GPU. If CUDA is available, the requested GPU is selected automatically; otherwise, HIGS falls back to CPU execution.

## Installation

Clone the repository and create an isolated Python environment:

```bash
git clone <repository-url>
cd <repository-directory>
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

PyTorch installation may depend on the local CUDA version. For a platform-specific GPU installation, use the installation command provided by the official PyTorch documentation.

## Quick Start

Run the experiment with the default HIGS configuration:

```bash
python3 main.py
```

The default configuration uses the included Amazon hierarchy and test set, five workers, three shared anchors per task, an anchor pool of 50 nodes, and a target posterior threshold of 0.90.

## Command-Line Usage

The complete default command is:

```bash
python3 main.py \
  --hierarchy data/hierarchy.json \
  --test-set data/test_set.json \
  --gpu-id 0 \
  --workers 5 \
  --shared-anchor-count 3 \
  --anchor-pool-size 50 \
  --threshold 0.90 \
  --num-batches 1 \
  --max-tasks 1000
```

### Arguments

| Argument | Default | Description |
|:--|:---|:-:|
| `--hierarchy` | `data/hierarchy.json` | Path to the hierarchy JSON file |
| `--test-set` | `data/test_set.json` | Path to the target test-set JSON file |
| `--gpu-id` | `0` | CUDA device index used when CUDA is available |
| `--workers` | `5` | Number of simulated workers |
| `--shared-anchor-count` | `3` | Number of shared anchor queries used to warm up each task |
| `--anchor-pool-size` | `50` | Number of nodes in the generated anchor candidate pool |
| `--threshold` | `0.90` | Posterior probability required to terminate target inference |
| `--num-batches` | `1` | Number of passes over the selected test tasks |
| `--max-tasks` | `1000` | Maximum number of test tasks processed per batch |

The default worker pool contains seven ground-truth ability values, so `--workers` currently accepts values from 1 through 7. To use more workers, extend `worker_pool` in `higs/config.py`.

The root node is reserved for the initial gold query. Consequently, `--anchor-pool-size` must be greater than `--shared-anchor-count` when shared anchors are enabled.

## Data Format

### Hierarchy

`data/hierarchy.json` is an adjacency list indexed by node ID. Each entry contains the direct children of that node, and node `0` is the root.

```json
[
  [1, 2],
  [3],
  [],
  []
]
```

In this example, node `0` has children `1` and `2`, while node `1` has child `3`.

### Test Set

`data/test_set.json` is a JSON list of target node IDs:

```json
[3, 2, 1]
```

Every child and target ID must be an integer in the range from `0` to the number of hierarchy nodes minus one. Inputs are validated when the experiment starts.

## Using Custom Data

Provide alternative hierarchy and test-set files through the command line:

```bash
python3 main.py \
  --hierarchy path/to/hierarchy.json \
  --test-set path/to/test_set.json
```

No source-code changes are required as long as both files follow the documented JSON formats.
