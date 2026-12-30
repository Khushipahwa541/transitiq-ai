# TransitIQ AI

> **Local setup** — Serialized model files are excluded. After installing dependencies, run `python -m transitiq.train` from the project root before starting the Python application.

**Uncertainty-aware transit routing with quantile machine learning, graph optimization, and grounded generative AI.**

A commuter faces a choice: the scheduled fastest route is not always the most reliable. TransitIQ predicts corridor-level delays from pre-departure conditions, ranks feasible routes according to a user's risk preference, retrieves operating-policy evidence, and optionally generates a cited decision brief.

> Research/portfolio prototype. All journeys, city stations and policy excerpts are fictional and synthetic. The software does not access live transport systems.

## Quick start

Python **3.12** is recommended. The model is already trained and bundled (only load joblib artifacts from a trusted source).

Windows:
```powershell
.\start.cmd
```

Ubuntu/macOS:
```bash
chmod +x start.sh
./start.sh
```

Open **http://127.0.0.1:8000**. The API's interactive docs are at **http://127.0.0.1:8000/docs**.

Manual setup:
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn transitiq.api:app --host 127.0.0.1 --port 8000
```

The dashboard loads station pairs, five scenarios, and a risk slider. Click Find best route to compare paths, see the network graph, median estimate, conservative budget, transfers, and retrieved evidence. The separately delivered standalone HTML works without installing Python; its segment predictions were exported from the trained model and graph search executes in the browser. It does not call an LLM.

## Enable actual generative AI (optional)

The backend supports a configurable chat-completions-compatible endpoint. Provide your own local model/server or authorized hosted endpoint. No API credential is included. A local model is a good option for your 6 GB GPU, but compatibility, model size, and latency depend on the server and hardware. The code does not download a model automatically.

Set environment variables in the same shell that starts the server:
```bash
export TRANSITIQ_LLM_URL='http://localhost:11434/v1/chat/completions'
export TRANSITIQ_LLM_MODEL='YOUR_INSTALLED_MODEL'
# Optional, only if your endpoint requires it:
# export TRANSITIQ_LLM_KEY='YOUR_SECRET'
python -m uvicorn transitiq.api:app --host 127.0.0.1 --port 8000
```
PowerShell uses `$env:TRANSITIQ_LLM_URL = "..." ` and `$env:TRANSITIQ_LLM_MODEL = "..." `.
Enable the GenAI checkbox on the dashboard before planning. The example URL assumes a local compatible server listening at that address; adapt to your server. The server is **not** included. Use the LLM only on the retrieved fictional data.

The backend sends a constrained JSON prompt with route facts and retrieved passages, parses the model response, checks response shape, rejects unknown/repeated citation IDs and unsupported numeric or link content, and falls back to a labeled deterministic explanation on failure. The AI never decides the route or changes model estimates. Citation membership checks do not guarantee semantic grounding; this would require human or entailment evaluation. Successful and failed responses were tested with mocks, not a live external model.

## Architecture

```mermaid
flowchart LR
  A[Synthetic historical journeys] --> B[Chronological split]
  B --> C[Train median and upper quantile regressors]
  C --> D[Calibrate upper bounds]
  D --> E[Model artifact]
  F[Journey and risk preference] --> G[FastAPI]
  E --> H[Batch segment inference]
  G --> H
  H --> I[Enumerate feasible paths]
  I --> J[Risk-adjusted ranking]
  J --> K[Policy TF-IDF retrieval]
  K --> L[Optional generative AI]
  L --> M[Schema and citation validation]
  M --> N[Dashboard]
  J --> N
  K --> N
```

### Modeling

- 34,800 seeded synthetic records across 240 simulated days; 30 directed corridors, 8 stations.
- Features: segment length, scheduled duration, transit priority, departure hour, weekday, rain, traffic index, event flag.
- Target: nonnegative delay, in minutes. The synthetic generator injects nonlinear interactions, heavy-tailed incidents, noise, day-level shocks, and temporal drift.
- Train: days 0–167 (24,360 rows). Calibration: 168–203 (5,220). Test: 204–239 (5,220). No random row split.
- Baseline: empirical median and P90 by corridor and peak/off-peak bucket, trained only on train days.
- Two histogram gradient boosting regressors trained with pinball loss at quantiles 0.5 and 0.9.
- One-sided residual calibration: add the nonnegative empirical 90% conformal-style residual quantile from the calibration set. Ensure upper >= median.
- Calibration's usual finite-sample guarantees assume exchangeability; drift in this experiment violates that assumption. Use measured coverage, not a promise.

### Test results (actual run, synthetic)

| Metric | Historical baseline | Quantile ML | Calibrated ML |
|---|---:|---:|---:|
| MAE (min) | 2.027 | 1.814 | 1.814 |
| RMSE (min) | 2.795 | 2.417 | 2.417 |
| Upper bound coverage | 82.85% | 78.75% | 88.10% |
| P90 pinball loss | 0.539 | 0.452 | 0.405 |
| Mean upper width (min) | 3.350 | 2.644 | 3.384 |

Relative MAE reduction: **10.5%**. Calibration offset: **0.740 min**. The 90% target is not achieved on later held-out days. See `artifacts/metrics.json` and `artifacts/evaluation.json` for scenario slices and a six-query retrieval smoke test.

### Routing algorithm

For a simple path of up to four directed links:

- Scheduled total = scheduled link durations + 3 minutes per transfer.
- Median-style estimate M = scheduled total + sum of median segment delays.
- Conservative budget U = scheduled total + sum of calibrated upper segment delays.
- Score = M + risk × (U − M), where risk is between 0 and 1.
- Rank by score, then M, then route ID. No repeated stations.

Sums of segment medians/upper bounds are **heuristics**, not calibrated route medians or P90s; correlated delays and uncertain transfer times would require a joint model. Bounded depth-first enumeration is transparent for this tiny graph. For a larger static graph, nonnegative additive edge weights permit Dijkstra/A*; real time-dependent networks additionally require timetable/state modeling and appropriate algorithms.

### RAG

A fictional six-document transit policy corpus with stable IDs. Retriever: TF-IDF unigrams/bigrams + cosine similarity, top three positive matches. The query is derived from scenario and route features. The language model receives selected facts + evidence, returns a short JSON rationale and citation IDs. The server owns all decision scores and citations.

## API

```bash
curl -X POST http://127.0.0.1:8000/api/plan \
  -H 'Content-Type: application/json' \
  -d '{"origin":"North Gate","destination":"Airport","hour":8,"weekday":1,"rain":0.2,"traffic":0.65,"event":0,"risk":0.6,"use_llm":false}'
```

- GET /health — confirms model can load.
- GET /api/config — network metadata and benchmark results.
- POST /api/plan — validated context and risk input; up to eight sorted paths, evidence, explanation mode, latency and candidate count.
- POST body ranges: hour 0–23, weekday 0–6 (Monday–Sunday), rain/traffic 0–1, event 0/1, risk 0–1; known distinct stations required.
- Invalid request returns 400 or 422. No auth, user storage, or rate limiting; local research deployment only. Do not expose to the internet without production security controls.

## Reproducibility

```bash
python -m transitiq.data --output artifacts/synthetic_journeys.csv
python -m transitiq.train
python -m transitiq.evaluate
python -m unittest discover -s tests -v
python -m transitiq.demo
# optional, with Node.js installed:
python -m tests.check_demo_parity
```

Train and test on CPU. Set `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=2` if using a highly parallel machine. The data generator is deterministic, and dependencies pin the ML library versions. The model should be retrained if versions differ.

Docker (optional, requires installed Docker):
```bash
docker build -t transitiq-ai .
docker run --rm -p 127.0.0.1:8000:8000 transitiq-ai
```

GitHub Actions workflow retrains and executes unit/integration tests on push and pull request. Docker and the hosted workflow are included but have not been executed in this environment. The HTML script was syntax-checked, and its optimizer is checked against the Python backend with the optional Node.js script. Full visual browser testing was unavailable because the local Chromium executable was missing.

## Repository

```
transitiq/
  network.py       fictional graph, features and scenarios
  data.py          reproducible synthetic data generation
  train.py         quantile ML, calibration and evaluation
  evaluate.py      slice metrics and retrieval smoke benchmark
  planner.py       inference + constrained graph search
  rag.py           retrieval, optional LLM call and validation
  api.py           FastAPI endpoints
  demo.py          portable HTML export
web/index.html    responsive dashboard
artifacts/        model, actual metrics, evaluation and test logs
tests/            unit + API integration tests
.github/workflows/ci.yml
Dockerfile
start.cmd / start.sh
INTERVIEW_GUIDE.md
```

## Production roadmap

1. Replace synthetic data with authorized historical AVL/GTFS-derived feeds and timestamped weather/traffic inputs; verify licensing and real-time availability.
2. Use rolling backtests across corridors and seasonal regimes, monitor drift, coverage and performance by route/condition; compare against gradient boosting alternatives.
3. Fit joint route uncertainty including correlated segments, actual transfer distributions and missed connections.
4. Dynamic timetable graph, streaming feature ingestion, model versioning and observability; cache segment estimates with short TTL.
5. Larger policy corpus with source metadata, hybrid retrieval, independent relevance labels, grounded-answer evaluation and abstention.
6. Authentication, input rate limiting, secrets management, service timeouts, queueing, signed model artifacts and safe staged deployment.

## Responsible demo

Do not present this as a deployed public transit service or imply the synthetic metrics are real-world results. Do not claim live GenAI evaluation. Learn and reproduce each component before describing it as your own engineering work.

