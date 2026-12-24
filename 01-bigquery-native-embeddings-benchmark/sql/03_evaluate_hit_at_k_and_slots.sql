-- 1. Evaluate Top-10 Vector Search Retrieval with Asymmetric Query Prefix
WITH embedded_queries AS (
  SELECT
    query_id,
    expected_doc_id,
    query_bucket,
    ml_generate_embedding_result AS q_embedding
  FROM ML.GENERATE_EMBEDDING(
    MODEL `YOUR_GCP_PROJECT_ID.bq_embed_bench.m_embeddinggemma_2`,
    (
      SELECT
        query_id,
        expected_doc_id,
        query_bucket,
        CONCAT('task: search result | query: ', query_text) AS content
      FROM `YOUR_GCP_PROJECT_ID.bq_embed_bench.eval_queries`
    ),
    STRUCT(TRUE AS flatten_json_output)
  )
),
search_hits AS (
  SELECT
    q.query_id,
    q.query_bucket,
    q.expected_doc_id,
    base.doc_id AS retrieved_doc_id,
    distance,
    ROW_NUMBER() OVER (PARTITION BY q.query_id ORDER BY distance ASC) AS rank_pos
  FROM VECTOR_SEARCH(
    TABLE `YOUR_GCP_PROJECT_ID.bq_embed_bench.corpus_embedded_gemma2`,
    'embedding',
    TABLE embedded_queries,
    query_column_to_search => 'q_embedding',
    top_k => 10,
    distance_type => 'COSINE'
  )
)
SELECT
  query_bucket,
  COUNT(DISTINCT query_id) AS total_queries,
  ROUND(AVG(IF( min_hit_rank <= 1, 1.0, 0.0 )) * 100, 2) AS hit_at_1_pct,
  ROUND(AVG(IF( min_hit_rank <= 5, 1.0, 0.0 )) * 100, 2) AS hit_at_5_pct,
  ROUND(AVG(IF( min_hit_rank <= 10, 1.0, 0.0 )) * 100, 2) AS hit_at_10_pct
FROM (
  SELECT
    query_id,
    query_bucket,
    MIN(IF(retrieved_doc_id = expected_doc_id, rank_pos, 999)) AS min_hit_rank
  FROM search_hits
  GROUP BY query_id, query_bucket
)
GROUP BY query_bucket
ORDER BY query_bucket;

-- 2. Inspect Exact Slot-ms & Wall-Clock Duration from Regional INFORMATION_SCHEMA
SELECT
  job_id,
  TIMESTAMP_DIFF(end_time, start_time, MILLISECOND) / 1000.0 AS runtime_sec,
  total_slot_ms,
  total_bytes_processed
FROM `region-asia-northeast3`.INFORMATION_SCHEMA.JOBS_BY_PROJECT
WHERE creation_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 2 HOUR)
  AND state = 'DONE'
  AND query LIKE '%ML.GENERATE_EMBEDDING%'
ORDER BY creation_time DESC
LIMIT 20;
