# Module 04: LangGraph + Vertex AI + Model Armor Stateful Agent

Reference `StateGraph` architecture combining **LangGraph** conditional edge routing with **Google Cloud Vertex AI (`asia-northeast3`)**, **BigQuery `VECTOR_SEARCH` asymmetric-prefix retrieval**, and **Model Armor + Korean Cloud DLP (SDP) pre/post PII & prompt-injection guardrails**.

## Node Topology

`START -> input_guard --(conditional edge)--> bq_retriever -> vertex_llm -> output_guard -> END`

- Short-circuits to `END` immediately on prompt-injection detection (`BLOCKED_PROMPT_INJECTION`) before incurring BigQuery slot scan or Vertex AI token charges.
- Masks both global email addresses and Korean mobile numbers (`010-XXXX-XXXX`) at ingress and egress.
- Includes `PRODUCTION_LANGGRAPH_SNIPPET` showing direct `langgraph.graph.StateGraph` + `langchain_google_vertexai.ChatVertexAI` wiring.
