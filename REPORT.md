# MLOps Assignment 2 Report

## 1. Serving configuration

The final system was run on a Nebius VM with one NVIDIA H100 80GB GPU.

Model:
Qwen/Qwen3-30B-A3B-Instruct-2507

Serving:
vLLM OpenAI-compatible API at http://localhost:8000/v1

Agent API:
FastAPI / Uvicorn at http://localhost:8001/answer

Final vLLM configuration:

- max model length: 8192
- GPU memory utilization: 0.90
- max num seqs: 64
- prefix caching: enabled

The final startup command is saved in scripts/start_vllm_h100.sh.

I increased max-num-seqs from 32 to 64 to allow more concurrent active sequences during load testing. Prefix caching was enabled because many requests share similar schema and instruction prefixes.

Evidence:
- screenshots/vllm_manual_query.png

## 2. Agent design

The agent is implemented as a LangGraph text-to-SQL workflow.

Graph flow:

attach_schema -> generate_sql -> execute -> verify

If verification fails, the graph loops through:

revise -> execute -> verify

The loop is capped by MAX_ITERATIONS = 3.

Implemented nodes:

- attach_schema: renders the SQLite schema.
- generate_sql: calls the LLM to generate the first SQLite SELECT query.
- execute_sql: runs the query against the selected SQLite database.
- verify: checks whether the result plausibly answers the question.
- revise: repairs the SQL when verification fails.

A manual smoke test showed the loop working. The first SQL for the Australian Grand Prix coordinates returned duplicate rows. The verifier rejected it and requested DISTINCT. The revised SQL returned the correct single row:

SELECT DISTINCT c.lat, c.lng
FROM circuits c
JOIN races r ON c.circuitId = r.circuitId
WHERE r.name = 'Australian Grand Prix';

Returned row:
[-34.9272, 138.617]

## 3. Observability

Grafana was expanded from the starter dashboard into a final serving dashboard with six panels:

1. Requests running / waiting
2. Token throughput
3. End-to-end request latency
4. Time to first token
5. KV cache usage
6. Prefix cache hit rate

Dashboard file:
infra/grafana/provisioning/dashboards/serving.json

Grafana evidence:
- screenshots/grafana_serving.png
- screenshots/grafana_eval_run.png
- screenshots/grafana_before.png
- screenshots/grafana_after.png

Langfuse tracing was added through the Langfuse LangChain callback and explicit observe spans.

Observed trace/span names include:

- agent_answer
- LangGraph
- attach_schema
- generate_sql
- execute_sql
- verify
- revise

Tags/metadata were passed with the request, including:

- phase: final-submission
- run: langfuse-tags-screenshot
- model: qwen3-30b-a3b
- vm: h100

Langfuse evidence:
- screenshots/langfuse_trace.png
- screenshots/langfuse_tags.png

## 4. Evaluation results

The evaluation set contains 30 BIRD questions.

The eval runner compares the final SQL execution result against the gold SQL execution result on the same SQLite database.

Baseline eval file:
results/eval_baseline.json

Baseline summary:

- total questions: 30
- agent OK: 30 / 30
- final SQL execution OK: 30 / 30
- final correct: 12 / 30
- overall pass rate: 40.0%
- average latency: 1.35s
- p50 latency: 0.64s
- p95 latency: 3.77s
- max latency: 5.84s

Baseline per-iteration pass rate:

- iteration 0: 10 / 30 = 33.3%
- iteration 1: 12 / 30 = 40.0%
- iteration 2: 12 / 30 = 40.0%

After tuning eval file:
results/eval_after_tuning.json

After tuning summary:

- total questions: 30
- agent OK: 30 / 30
- final SQL execution OK: 30 / 30
- final correct: 12 / 30
- overall pass rate: 40.0%
- average latency: 1.33s
- p50 latency: 0.58s
- p95 latency: 4.28s
- max latency: 6.66s

Quality survived the serving tuning: the pass rate stayed at 40.0%.

## 5. Did the agent loop add value?

Yes, but modestly.

Iteration 0 passed 10 out of 30 questions, or 33.3%.

After verification and revision, the final result passed 12 out of 30 questions, or 40.0%.

The loop recovered 2 additional correct answers on the eval set. This shows that the verify-revise loop is useful, but it also increases latency because one user request can require multiple sequential LLM calls.

## 6. Load test and SLO diagnosis

The assignment target was p95 end-to-end latency under 5 seconds and 10+ RPS over a 5-minute window.

Final load test file:
results/load_final_4rps_300s.json

Final load configuration:

- requested RPS: 4.0
- duration: 300s
- total requests: 1200

Final load result:

- achieved RPS: 3.33
- successful requests: 1189 / 1200
- timeouts: 8
- HTTP errors: 1
- client errors: 2
- p50 latency: 2.05s
- p95 latency: 13.89s
- p99 latency: 18.15s
- max latency: 37.45s

The SLO was missed.

The main bottleneck appears to be the multi-step agent flow, not only raw vLLM serving. A single external /answer request can trigger several sequential operations:

generate_sql -> execute_sql -> verify -> revise -> execute_sql -> verify

This improves correctness for some examples, but it increases tail latency and limits throughput.

## 7. Tuning iteration log

Observation:
The starter Grafana dashboard only showed a small part of serving behavior.

Action:
Expanded Grafana to include request queue, token throughput, E2E latency, TTFT, KV cache usage, and prefix cache hit rate.

Result:
The dashboard became useful for separating vLLM serving behavior from agent-level latency.

Observation:
Load tests showed high tail latency.

Hypothesis:
The bottleneck was partly agent orchestration, because each request may perform multiple LLM calls.

Action:
Increased vLLM max-num-seqs from 32 to 64.

Result:
Serving concurrency improved, but the end-to-end SLO was still missed.

Observation:
Eval showed iteration 0 pass rate of 33.3% and final pass rate of 40.0%.

Conclusion:
The agent loop improves quality, but adds latency.

## 8. Final verdict

The system works end to end:

- vLLM serves Qwen3-30B-A3B on H100.
- The agent returns executable SQL and rows.
- The verify-revise loop is active.
- The loop improves eval pass rate from 33.3% to 40.0%.
- Grafana shows serving metrics.
- Langfuse shows agent traces with nested spans and tags.
- Evaluation and load-test artifacts are saved.

The SLO was not met. The final long load run achieved 3.33 RPS with p95 latency of 13.89s.

This is a working and observable SQL-agent prototype, with a metric-grounded diagnosis of why the SLO was missed.

## 9. What I would do with more time

1. Reduce LLM calls per request by using deterministic verification for simple cases such as duplicates, zero rows, SQL errors, and missing requested columns.
2. Cache rendered schemas and common prompt prefixes more aggressively.
3. Use a smaller or rule-based verifier instead of using the large model for every verification step.
4. Add request-level metrics for number of LLM calls, prompt tokens, completion tokens, SQL execution time, and verifier time.
5. Tune FastAPI/Uvicorn concurrency separately from vLLM.
6. Add more prompt examples for common BIRD schemas and common SQL failure modes.
