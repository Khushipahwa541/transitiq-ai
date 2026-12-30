# TransitIQ AI — Interview preparation

## 45-second pitch
TransitIQ AI is a research prototype for uncertainty-aware commuter routing. I generated a reproducible fictional dataset, trained two quantile gradient boosting models with chronological splits, and combined their estimates with bounded graph search. Rather than always recommending the shortest scheduled journey, the optimizer balances predicted duration and conservative delay estimates according to a user's risk preference. A TF-IDF retriever brings relevant policy evidence into an optional language model for a cited explanation. On the synthetic holdout, median-delay MAE was 1.81 minutes versus a 2.03-minute baseline. The calibrated upper delay coverage was 88.1%, below the 90% target, which gives a concrete reason to investigate drift and recalibration.

Use this pitch only after running and understanding the implementation. State clearly what you personally built or modified and which parts were AI-assisted.

## 5-minute demo flow

1. Start the local backend and open the dashboard.
2. Choose North Gate → Airport, Morning commute. Explain the risk slider and candidate route search.
3. Change the scenario to Heavy rain, then increase risk. Discuss how uncertainty affects ranking (the route may remain unchanged; scores and budgets still change).
4. Show alternative paths and the conservative delay budget. Explain why it is not a calibrated route probability.
5. Open the evidence panel. If you configured a compatible LLM, enable it and show the generative mode. Otherwise present the template mode honestly.
6. Explain the chronological evaluation split, baseline, measured improvement and calibration limitation.
7. Show API docs, tests, and training commands.

## Questions a strong interviewer could ask

| Question | Answer direction |
|---|---|
| Why quantile regressors rather than one regression? | Median targets robust central tendency; an upper quantile estimates asymmetric delay risk. |
| What is pinball loss? | For error e = y - prediction, loss = max(qe, (q-1)e); minimization estimates a conditional quantile. |
| Why chronological splitting? | Avoid evaluating on future-dependent historical statistics, and simulate deployment time shift. |
| Is 88.1% coverage a success? | Improvement, not a guarantee. Target is 90%; report undercoverage and monitor drift. |
| What is conformal-style calibration? | Compute y - upper prediction on calibration data; take finite-sample-adjusted empirical quantile as additive correction. The usual guarantee requires exchangeability. |
| Why can you sum upper estimates? | Only as a conservative path-ranking heuristic; not a route P90. A joint model/simulation can handle correlation. |
| Complexity of your graph search? | Bounded depth H ≤ 4, roughly O(b^H) candidates, each score O(H), sorting O(P log P). Enumeration is feasible at this size. |
| How would you scale graph search? | With additive nonnegative static edge weights, Dijkstra O((V+E) log V) or A*; for time-dependent transfers use expanded state and schedule-aware search. |
| What is RAG vs fine-tuning? | Retrieval supplies current evidence at inference; fine-tuning changes model parameters. Here policies are small, static and explicit. |
| Why TF-IDF over embeddings? | Small corpus, transparent baseline, no external embedding model. Test hybrid retrieval once corpus grows. |
| How is hallucination controlled? | Route computed outside the LLM; prompt contains facts, schema and citation checks; fallback on invalid output. Semantic claims remain unverified. |
| How would you measure generative quality? | Independently labeled retrieval queries, evidence entailment, citation precision/recall, abstention, factual errors, latency and failure rates. |
| How do you prevent leakage? | Only pre-departure features; temporal train/cal/test separation; no test-derived baseline or calibration. |
| Why synthetic data? | Easy reproduction, no access/licensing dependency; limits real-world generalization. Validate on authorized real feeds next. |
| How do you protect privacy? | Current data is synthetic and no user records stored. Production should minimize data, authenticate requests and govern LLM destinations. |
| What if LLM server fails? | Route response remains useful; bounded timeout and labeled deterministic fallback. |
| What if calibration deteriorates? | Monitor per-cohort coverage and interval width on labeled outcomes; rolling recalibration or retrain, with alarms and versioned rollback. |
| How to separate services? | Ingestion & feature service → inference cache → route service → retrieval/explanation service; asynchronous LLM calls and observability. |
| What is the largest weakness? | Real-world data, season/road network dynamics and joint path validation are absent; generation endpoint only mocked in tests. |

## Strengthen the project before applying

- Run and explain the code yourself; implement at least one meaningful feature independently (e.g. Dijkstra, rolling calibration, actual authorized dataset adapter, or semantic evaluation).
- Use Git commit history to demonstrate iterative development. Do not hide assistance or misrepresent experience.
- Record a short screen demo and add screenshots to your GitHub README.
- Add a live model integration demonstration with your own endpoint, measure its latency, and include independently reviewed grounding metrics.
- Never claim guaranteed recruiter selection.

## Resume bullet (adjust after verifying)

- Built an uncertainty-aware transit-routing prototype integrating quantile regression, temporal calibration, bounded graph optimization, and retrieval-grounded LLM explanations; reduced median-delay MAE by 10.5% vs. a historical baseline on 5,220 held-out **synthetic** journeys.
- Implemented FastAPI inference, a responsive interactive dashboard, validated citation output and fallback logic, and 11 automated unit/integration tests.

## Minimal system-design discussion
For production, ingest timestamped bus telemetry into a stream, compute feature snapshots, publish a versioned model, batch-predict active edges, cache estimates by corridor and time bucket, query a schedule-aware route engine, then asynchronously generate explanations. Separate predictions and decisions from language generation. Monitor availability, P95/P99 latency, MAE, calibration coverage, route outcomes, and actual grounded-answer metrics. Handle stale data with explicit age indicators and fallbacks rather than inventing real-time accuracy.
