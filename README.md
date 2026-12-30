# GCP Enterprise AI Benchmarks & Production Blueprints

I maintain this repository to keep the exact GoogleSQL queries, evaluation scripts, and reference code behind the benchmarks I run in Google Cloud's Seoul region (`asia-northeast3`).

Everything here uses placeholder project IDs (`YOUR_GCP_PROJECT_ID`) and synthetic test data so you can run it safely in your own sandbox.

## What is inside

1. **`01-bigquery-native-embeddings-benchmark/`**
   SQL and Python evaluation harness from testing BigQuery's built-in `embeddinggemma-2` and `embeddinggemma-300m` models against `gemini-embedding-2` and `gemini-embedding-001` on 10,125 documents and 940 queries. Includes the SQL prompt-prefix pattern (`title: ... | text: ...` vs `task: search result | query: ...`) that pushed `Hit@5` from 79.4% to **92.11%**, plus the batch splitter needed to avoid BigQuery's 2,500 CPU-second on-demand query cap on `embeddinggemma-300m`.

2. **`02-adk-6layer-production-agent/`**
   Clean reference code for a 6-layer enterprise agent setup on Google Cloud: ADK routing, MCP tool registration, an A2A `/.well-known/agent.json` descriptor, L1/L2 memory interfaces (Valkey + Firestore), pre/post prompt-injection and PII filtering modeled on Model Armor, and least-privilege Terraform IAM.

3. **`03-bigquery-managed-ai-functions-distillation/`**
   SQL patterns and a break-even calculator for BigQuery `AI.IF`, `AI.CLASSIFY`, and `AI.SCORE` in `MINIMIZE_COST` mode—showing why distillation only kicks in at 1,300+ rows and why real dollar savings over raw `AI.GENERATE` start around 10,000+ rows.


4. **`04-langgraph-vertex-ai-model-armor/`**
   Stateful LangGraph workflow (`StateGraph` conditional routing) paired with `ChatVertexAI`, BigQuery vector retrieval, and pre/post Model Armor + Korean PII guardrails that short-circuit prompt-injection attempts before downstream token or slot spend.

## Run local verification tests

No cloud credentials or third-party packages are required to run the local unit tests:

```bash
python3 -m unittest discover -s tests -v
```

## Articles & Contact

- Medium (English): https://medium.com/@ccman82
- Velog (Korean): https://velog.io/@ccman82
- Google Developer Profile: https://g.dev/ccman82
- DEV Community (English): https://dev.to/ccman82
- Kaggle Public Benchmark Dataset: https://www.kaggle.com/datasets/ahnjaeyoon/gcp-enterprise-ai-cost-and-latency-benchmarks-2026

- Speaker Profile & Talks (Sessionize): https://sessionize.com/jaeyoon-ahn/
