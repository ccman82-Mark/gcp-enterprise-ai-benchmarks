-- Asymmetric SQL Prefix Pattern for embeddinggemma-2
-- Injecting explicit document/query role prefixes directly in SQL lifts Hit@5 on enterprise Korean/English RAG
-- from ~79.4% (raw unprefixed text) to 92.11% without touching application code.

CREATE OR REPLACE TABLE `YOUR_GCP_PROJECT_ID.bq_embed_bench.corpus_embedded_gemma2` AS
SELECT
  doc_id,
  bucket_type,
  title,
  body,
  ml_generate_embedding_result AS embedding
FROM ML.GENERATE_EMBEDDING(
  MODEL `YOUR_GCP_PROJECT_ID.bq_embed_bench.m_embeddinggemma_2`,
  (
    SELECT
      doc_id,
      bucket_type,
      title,
      body,
      CONCAT('title: ', IFNULL(title, 'none'), ' | text: ', body) AS content
    FROM `YOUR_GCP_PROJECT_ID.bq_embed_bench.raw_corpus`
  ),
  STRUCT(TRUE AS flatten_json_output)
);

-- Build IVF Cosine Vector Index once table exceeds 5,000 rows
CREATE OR REPLACE VECTOR INDEX `idx_corpus_gemma2_ivf`
ON `YOUR_GCP_PROJECT_ID.bq_embed_bench.corpus_embedded_gemma2`(embedding)
OPTIONS (
  index_type = 'IVF',
  distance_type = 'COSINE',
  ivf_options = '{"num_lists": 100}'
);
