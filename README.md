# AutoRAG Pipeline Deployment

> Extract, deploy, and serve an optimized RAG pipeline as Python code, a REST API, or an interactive web chat interface.

## Overview

### What is this?

This workflow takes the output of an [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG) optimization trial and turns it into a production-ready service. AutoRAG automatically evaluates hundreds of RAG pipeline configurations to find the best combination of retrieval, reranking, and generation modules. This project handles everything that comes after that optimization: extracting the winning configuration, loading it as an executable pipeline, and serving it through the interface of your choice.

### Why use this?

After running AutoRAG's optimization process, you have a trial directory full of evaluation results -- but no straightforward way to use the best pipeline in production. You would need to manually read summary files, reconstruct the configuration, wire up module instantiation, and build serving infrastructure. This workflow automates all of that into a few commands.

### When to use this?

Use this workflow when you have completed an AutoRAG evaluation trial and want to:

- Run the optimized pipeline from Python code
- Deploy it as a REST API for integration with other services
- Launch a web chat interface for demos or interactive testing
- Evaluate the optimized pipeline on a held-out test dataset

**Example use cases:**

- Deploy a customer support RAG system that was optimized with AutoRAG
- Create a demo interface for stakeholders to test the pipeline interactively
- Run the extracted pipeline in a batch processing job
- Verify that optimization results generalize to unseen test data

---

## Quick Start

### Prerequisites

- Python 3.10+
- A completed AutoRAG evaluation trial directory
- API keys for any LLM/embedding services used by the pipeline (e.g., `OPENAI_API_KEY`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-marker-inc-korea-autorag-pipeline-deployment.git
cd workflow-marker-inc-korea-autorag-pipeline-deployment
pip install -r requirements.txt
```

### Basic Usage

**1. Extract the best configuration from a trial:**

```bash
python scripts/extract_config.py --trial_path /path/to/trial_dir
```

**2. Run a query through the pipeline:**

```bash
python scripts/run_pipeline.py \
    --yaml_path /path/to/trial_dir/best.yaml \
    --project_dir /path/to/project \
    --query "What is retrieval augmented generation?"
```

**3. Start an API server:**

```bash
python scripts/serve_api.py \
    --yaml_path /path/to/trial_dir/best.yaml \
    --project_dir /path/to/project \
    --port 8000
```

**4. Launch a web chat interface:**

```bash
python scripts/serve_web.py \
    --trial_path /path/to/trial_dir \
    --frontend gradio
```

---

## Project Structure

```
workflow-marker-inc-korea-autorag-pipeline-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── example_best.yaml          # Example extracted pipeline config
├── src/
│   ├── __init__.py
│   ├── config_extraction/         # Step 1: Extract best pipeline config
│   │   ├── __init__.py
│   │   └── extractor.py           # extract_best_config, summary_df_to_yaml
│   ├── runner/                    # Steps 2-3: Load and execute pipeline
│   │   ├── __init__.py
│   │   ├── base_runner.py         # BaseRunner with module instantiation
│   │   └── runner.py              # Runner.run() for code-based usage
│   ├── api/                       # Step 4: REST API deployment
│   │   ├── __init__.py
│   │   ├── models.py              # Pydantic request/response schemas
│   │   ├── server.py              # ApiRunner with Quart endpoints
│   │   └── swagger.yml            # OpenAPI 3.0 specification
│   └── web/                       # Step 5: Web chat interfaces
│       ├── __init__.py
│       ├── gradio_runner.py       # Gradio-based chat UI
│       └── streamlit_app.py       # Streamlit-based chat UI
├── scripts/
│   ├── extract_config.py          # CLI: Extract best config from trial
│   ├── run_pipeline.py            # CLI: Run queries through the pipeline
│   ├── serve_api.py               # CLI: Start REST API server
│   ├── serve_web.py               # CLI: Launch web chat interface
│   └── evaluate_test.py           # CLI: Evaluate on test dataset
└── tests/
    ├── __init__.py
    ├── test_config_extraction.py   # Tests for config extraction logic
    └── test_api_models.py          # Tests for API Pydantic models
```

**Why this structure?** This is an inference/serving workflow with multiple deployment modes. The code is organized by deployment concern: `config_extraction` handles trial-to-config conversion, `runner` handles pipeline execution, `api` handles HTTP serving, and `web` handles interactive frontends. Each `scripts/` entry point corresponds to a workflow step, making the six-step process immediately visible.

---

## Configuration

The pipeline is configured through a YAML file that specifies exactly one module per node. This file is generated by `extract_config.py` from an evaluated trial, or can be written manually.

See `config/example_best.yaml` for the full structure.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `node_lines[].nodes[].module_type` | The module class to use for each pipeline node | Set by optimization |
| `node_lines[].nodes[].strategy` | Evaluation strategy and metrics for the node | From original config |
| `vectordb[].db_type` | Vector database backend (`chroma`, etc.) | `chroma` |
| `vectordb[].embedding_model` | Embedding model for vector search | `openai` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Required if the pipeline uses OpenAI models |
| `PROJECT_DIR` | Set automatically by the runner; points to the project data directory |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Extract Best Pipeline Configuration

After running AutoRAG's optimization, you have a trial directory with evaluation results. Extract the winning configuration:

```bash
python scripts/extract_config.py \
    --trial_path /path/to/project/trial_0 \
    --output_path config/best.yaml
```

This reads `summary.csv` (which records the best module per node) and the original `config.yaml` to produce a minimal pipeline config.

#### Step 2-3: Run Pipeline Queries

Execute queries from Python or the command line:

```bash
# Single query from CLI
python scripts/run_pipeline.py \
    --yaml_path config/best.yaml \
    --project_dir /path/to/project \
    --query "What are the benefits of RAG?"
```

```python
# From Python code
from src.runner import Runner

runner = Runner.from_yaml("config/best.yaml", project_dir="/path/to/project")
answer = runner.run("What are the benefits of RAG?")
print(answer)

# Or load directly from a trial folder
runner = Runner.from_trial_folder("/path/to/project/trial_0")
```

#### Step 4: Deploy as REST API

Start an async HTTP server with four endpoints:

```bash
python scripts/serve_api.py \
    --yaml_path config/best.yaml \
    --project_dir /path/to/project \
    --host 0.0.0.0 \
    --port 8000
```

Then query it:

```bash
# Full pipeline
curl -X POST http://localhost:8000/v1/run \
    -H "Content-Type: application/json" \
    -d '{"query": "What is RAG?"}'

# Retrieval only (no generation)
curl -X POST http://localhost:8000/v1/retrieve \
    -H "Content-Type: application/json" \
    -d '{"query": "What is RAG?"}'

# Streaming response
curl -X POST http://localhost:8000/v1/stream \
    -H "Content-Type: application/json" \
    -d '{"query": "What is RAG?"}'

# Version info
curl http://localhost:8000/version
```

Add `--remote` to expose the server publicly via ngrok.

#### Step 5: Deploy as Web Chat Interface

**Gradio** (recommended for most use cases):

```bash
python scripts/serve_web.py \
    --trial_path /path/to/project/trial_0 \
    --frontend gradio \
    --port 7680
```

**Streamlit** (alternative with conversation history):

```bash
python scripts/serve_web.py \
    --trial_path /path/to/project/trial_0 \
    --frontend streamlit
```

#### Step 6: Evaluate on Test Dataset

Verify the pipeline generalizes to unseen data:

```bash
python scripts/evaluate_test.py \
    --qa_data_path /path/to/test_qa.parquet \
    --corpus_data_path /path/to/test_corpus.parquet \
    --yaml_path config/best.yaml \
    --project_dir ./test_evaluation
```

### Advanced Options

All scripts support `--help` for full argument documentation:

```bash
python scripts/serve_api.py --help
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all function signatures. Logging uses Python's built-in `logging` module.

---

## References

- [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG) - The source framework for RAG pipeline optimization
- [AutoRAG Documentation](https://marker-inc-korea.github.io/AutoRAG/) - Official docs covering evaluation, deployment, and API endpoints
- [AutoRAG API Endpoint Docs](https://marker-inc-korea.github.io/AutoRAG/deploy/api_endpoint.html) - Detailed API endpoint documentation

---

## License

This project is provided under the same license as [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG).
