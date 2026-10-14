# Product Categorization with HIGS 

This repository contains a multi-agent product categorization framework based on HIGS and Amazon. The included experiment uses three normal workers, one controlled spammer, and one adversarial worker. 

## Requirements

- $\geq$ Python 3.10
- $\geq$ NumPy 1.24
- $\geq$ PyTorch 2.0
- $\geq$ Pydantic 2.7
- LangChain 1.x
- An OpenAI-compatible chat and embedding endpoint, or another provider supported by LangChain

The experiment can run on CPU or GPU. When CUDA is available, `--gpu-id` selects the CUDA device.

## Installation

```bash
git clone <repository-url>
cd <repository-directory>/agent
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
cp .env.example .env
```

PyTorch installation may depend on the local CUDA version. Use the platform-specific installation command from the official PyTorch documentation when GPU support is required.

## Model Configuration

Edit `.env` and provide the five worker models, an embedding model, and API credentials:

```dotenv
HIGS_LLM_NORMAL_1_MODEL=openai:NORMAL_WORKER_1_MODEL
HIGS_LLM_NORMAL_2_MODEL=openai:NORMAL_WORKER_2_MODEL
HIGS_LLM_NORMAL_3_MODEL=openai:NORMAL_WORKER_3_MODEL
HIGS_LLM_SPAMMER_MODEL=openai:SPAMMER_WORKER_MODEL
HIGS_LLM_ADVERSARIAL_MODEL=openai:ADVERSARIAL_WORKER_MODEL
HIGS_LLM_EMBEDDING_MODEL=EMBEDDING_MODEL_ID
API_KEY=YOUR_API_KEY
URL=YOUR_OPENAI_COMPATIBLE_BASE_URL
```

Chat-model values use the LangChain `provider:model` format. The embedding model is the raw model ID expected by `langchain_openai.OpenAIEmbeddings` and must not include a provider prefix.

The embedding service reuses `API_KEY` and `URL` by default. To use a separate embedding endpoint, set:

```dotenv
EMBEDDING_API_KEY=YOUR_EMBEDDING_API_KEY
EMBEDDING_URL=YOUR_EMBEDDING_BASE_URL
```

## Validate the Project

Validate the taxonomy, task records, worker configuration, and argument constraints without making API calls:

```bash
python3 main.py --validate-only
```

The included dataset should report:

```json
{
  "status": "valid",
  "taxonomy_nodes": 21165,
  "leaf_labels": 17482,
  "tasks": 50
}
```

## Quick Start

Start with one product to control API cost:

```bash
python3 main.py \
  --max-tasks 1 \
  --max-query-rounds 18
```

Run all 50 case-study products with the default query limit:

```bash
python3 main.py \
  --max-tasks 50 \
  --max-query-rounds 24
```

## Complete Command-Line Configuration

```bash
python3 main.py \
  --taxonomy data/taxonomy.json \
  --input data/products.jsonl \
  --workers config/workers.json \
  --output outputs/predictions.jsonl \
  --summary-output outputs/summary.json \
  --query-log outputs/oracle_queries.jsonl \
  --threshold 0.90 \
  --shared-anchor-count 2 \
  --anchor-pool-size 8 \
  --max-query-rounds 24 \
  --max-tasks 50 \
  --em-iterations 6 \
  --adam-steps 30 \
  --em-window 1000 \
  --sibling-top-k 15 \
  --time-weight 0.0 \
  --gpu-id 0 \
  --seed 20260929
```

### Arguments

| Argument | Default | Description |
|---|---:|---|
| `--taxonomy` | `data/taxonomy.json` | Taxonomy JSON file |
| `--input` | `data/products.jsonl` | Product task JSONL file |
| `--workers` | `config/workers.json` | Five-worker configuration file |
| `--output` | `outputs/predictions.jsonl` | Per-task prediction output |
| `--summary-output` | `outputs/summary.json` | Aggregate report output |
| `--query-log` | `outputs/oracle_queries.jsonl` | Append-only LLM query log |
| `--threshold` | `0.90` | Posterior probability required for early termination |
| `--shared-anchor-count` | `2` | Shared anchor queries used for each task |
| `--anchor-pool-size` | `8` | Size of the generated anchor candidate pool |
| `--max-query-rounds` | `24` | Maximum non-gold queries per task, including shared anchors |
| `--max-tasks` | all | Maximum number of input tasks to process |
| `--em-iterations` | `6` | EM iterations after each query batch |
| `--adam-steps` | `30` | Adam steps in each M-step |
| `--em-window` | `300` | Maximum observation groups retained by EM |
| `--sibling-top-k` | `15` | Maximum sibling names included in a worker prompt |
| `--time-weight` | `0.0` | Weight assigned to the response-time loss |
| `--gpu-id` | `0` | CUDA device index |
| `--seed` | `20260929` | Python, NumPy, and PyTorch random seed |
| `--sequential-workers` | disabled | Call workers sequentially instead of in parallel |
| `--replay-only` | disabled | Require all answers to come from the query log |
| `--validate-only` | disabled | Validate local inputs without running the experiment |

The anchor pool must contain the root plus all requested shared anchors, so `--anchor-pool-size` must be greater than `--shared-anchor-count` when anchors are enabled.

## Worker Design

The default `config/workers.json` defines exactly five workers:

| Worker | Count | Behavior |
|---|---:|---|
| Normal | 3 | Attempts to return the correct subtree-membership answer |
| Spammer | 1 | Returns a deterministic 50/50 yes/no coin based on the query identity |
| Adversarial | 1 | Determines the likely correct answer and intentionally returns its opposite |

The deterministic spammer coin depends on the prompt version, task ID, node ID, query occurrence, and worker ID. It is independent of product semantics and supports reproducible robustness analysis.

## Taxonomy and Product Data

`data/taxonomy.json` contains a zero-based contiguous node list with root node `0`. Every node includes its category name, full path, parent relationship, children, depth, and leaf status.

`data/products.jsonl` contains 50 product tasks sampled across ten high-volume top-level Amazon categories. The set is balanced between 25 easy and 25 hard tasks. Gold paths, difficulty labels, and ambiguity tags are used only for evaluation and are not included as classification evidence in worker prompts.

When a candidate node has at most `--sibling-top-k` siblings, all sibling names are included in the prompt. For larger sibling sets, the program ranks sibling names by cosine similarity to the complete product text and includes the top entries. Embeddings and sibling selections are cached within one run.
