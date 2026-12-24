-- BigQuery Managed AI Functions (AI.IF, AI.CLASSIFY, AI.SCORE)
-- Measured threshold: MINIMIZE_COST local distillation triggers at >= 1,300 rows
-- Practical cost break-even vs raw AI.GENERATE: >= 10,000 rows in asia-northeast3.

-- 1. High-volume boolean triage with AI.IF
SELECT
  ticket_id,
  voc_text,
  AI.IF(
    ('Does this customer report indicate a production outage or billing block? Text: ', voc_text),
    connection_id => 'YOUR_GCP_PROJECT_ID.asia-northeast3.vertex_ai_conn',
    optimization_mode => 'MINIMIZE_COST'
  ) AS is_urgent_escalation
FROM `YOUR_GCP_PROJECT_ID.bq_ai_bench.customer_voc_10800`;

-- 2. Multi-class routing with AI.CLASSIFY
SELECT
  ticket_id,
  AI.CLASSIFY(
    voc_text,
    categories => ['network_interconnect', 'iam_permission', 'quota_limit', 'billing_invoice', 'general_inquiry'],
    connection_id => 'YOUR_GCP_PROJECT_ID.asia-northeast3.vertex_ai_conn',
    optimization_mode => 'MINIMIZE_COST'
  ) AS routed_category
FROM `YOUR_GCP_PROJECT_ID.bq_ai_bench.customer_voc_10800`;
