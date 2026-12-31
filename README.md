# Zenith LLMOps Platform — Local Prototype

Zenith is a local LLMOps project that brings together a data-ingestion script, a LoRA fine-tuning example, a FastAPI gateway, a React dashboard, SQLite telemetry and Prometheus configuration.

## Main parts

- `data_pipeline/data_ingestion.py` — prepares a JSONL dataset from local documents.
- `data_pipeline/fine_tune.py` — attempts PEFT/LoRA fine-tuning with Hugging Face libraries when the required packages and model are available.
- `gateway/app/` — request routing, prompt compression, simple guardrails, caching and telemetry.
- `dashboard/` — Vite/React interface for interacting with the gateway.
- `monitoring/` — Prometheus configuration and a dashboard definition.
- `docker-compose.yml` — local service configuration.
- `gateway/tests/test_gateway.py` — unit tests for selected gateway components.

## Fine-tuning: read this before using the saved weights

If the Hugging Face training dependencies are unavailable, `fine_tune.py` enters a simulation branch. That branch prints synthetic loss values and writes dummy adapter configuration/weight files so the workflow can be demonstrated. Those files are not a trained model and must not be loaded or described as fine-tuned weights.

The repository includes files under `data_pipeline/fine_tuned_weights/`; check their origin before using them. A real training run should record the base model, dataset, hardware, package versions, training settings and evaluation results.

## Gateway behavior

The gateway uses keyword-based intent classification and routing rules. It can call external model providers when keys are configured, but it also has fallback behavior for local demonstrations. Its guardrails are pattern-based checks, not a complete security system. The cost and quality metrics are estimates or heuristic scores, not independently validated measures.

## Local setup

Use Python 3.10 or later and Node.js for the dashboard. Install backend requirements from `gateway/requirements.txt` and dashboard packages from `dashboard/package.json`. Keep provider keys in a local `.env` file; do not commit credentials.

Start the gateway from the repository root:

```bash
cd gateway
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start the dashboard:

```bash
cd dashboard
npm install
npm run dev
```

## Current status

This is an integration and learning prototype. It is not a validated enterprise LLM platform. The earlier cost-saving, latency and production-readiness statements should not be treated as measured results. Add reproducible tests and benchmarks before making those claims.
