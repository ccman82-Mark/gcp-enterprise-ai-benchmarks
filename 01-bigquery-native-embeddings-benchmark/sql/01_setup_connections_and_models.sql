-- Replace YOUR_GCP_PROJECT_ID and asia-northeast3 with your target project and region.
-- Prerequisite: BigQuery Cloud Resource Connection `YOUR_GCP_PROJECT_ID.asia-northeast3.vertex_ai_conn`
-- with Vertex AI User (`roles/aiplatform.user`) granted to its service account.

CREATE SCHEMA IF NOT EXISTS `YOUR_GCP_PROJECT_ID.bq_embed_bench`
OPTIONS (location = 'asia-northeast3');

-- 1. Built-in Managed TPU Embedding Model (Recommended for production scale & 8,192-token docs)
CREATE OR REPLACE MODEL `YOUR_GCP_PROJECT_ID.bq_embed_bench.m_embeddinggemma_2`
REMOTE WITH CONNECTION `YOUR_GCP_PROJECT_ID.asia-northeast3.vertex_ai_conn`
OPTIONS (ENDPOINT = 'embeddinggemma-2');

-- 2. Built-in Local Slot CPU Embedding Model (Caution: ~508x higher slot-ms; batch <= 1,000 rows on on-demand billing)
CREATE OR REPLACE MODEL `YOUR_GCP_PROJECT_ID.bq_embed_bench.m_embeddinggemma_300m`
OPTIONS (MODEL_TYPE = 'EMBEDDING_GEMMA', ENDPOINT = 'embeddinggemma-300m');

-- 3. External Vertex AI Gemini Embedding 2 (8,192-token multimodal/text baseline)
CREATE OR REPLACE MODEL `YOUR_GCP_PROJECT_ID.bq_embed_bench.m_gemini_embedding_2`
REMOTE WITH CONNECTION `YOUR_GCP_PROJECT_ID.asia-northeast3.vertex_ai_conn`
OPTIONS (ENDPOINT = 'gemini-embedding-2');

-- 4. External Vertex AI Gemini Embedding 001 (2,048-token legacy baseline)
CREATE OR REPLACE MODEL `YOUR_GCP_PROJECT_ID.bq_embed_bench.m_gemini_embedding_001`
REMOTE WITH CONNECTION `YOUR_GCP_PROJECT_ID.asia-northeast3.vertex_ai_conn`
OPTIONS (ENDPOINT = 'gemini-embedding-001');
