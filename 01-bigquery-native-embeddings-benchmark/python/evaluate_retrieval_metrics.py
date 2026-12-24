"""Asymmetric prefix formatter and retrieval metric calculator (Hit@K, MRR@K) for BigQuery RAG benchmarks."""
from __future__ import annotations
from typing import Dict, Iterable, List, Sequence


def format_document_prompt(title: str | None, body: str) -> str:
    clean_title = (title or "none").strip() or "none"
    return f"title: {clean_title} | text: {body.strip()}"


def format_query_prompt(query: str) -> str:
    return f"task: search result | query: {query.strip()}"


def compute_retrieval_metrics(
    rankings: Sequence[Dict[str, object]],
    ks: Iterable[int] = (1, 5, 10),
) -> Dict[str, float]:
    """
    Compute Hit@K and MRR@10 over query result items.
    Each item expects: {"expected_doc_id": str, "retrieved_doc_ids": List[str]}
    """
    if not rankings:
        return {f"hit@{k}": 0.0 for k in ks} | {"mrr@10": 0.0}

    k_list = sorted(set(ks))
    hits = {k: 0 for k in k_list}
    rr_sum = 0.0

    for row in rankings:
        expected = str(row["expected_doc_id"])
        retrieved: List[str] = [str(x) for x in row.get("retrieved_doc_ids", [])]
        rank = None
        for idx, doc_id in enumerate(retrieved, start=1):
            if doc_id == expected:
                rank = idx
                break
        if rank is not None:
            for k in k_list:
                if rank <= k:
                    hits[k] += 1
            if rank <= 10:
                rr_sum += 1.0 / rank

    n = float(len(rankings))
    metrics = {f"hit@{k}": round((hits[k] / n) * 100.0, 2) for k in k_list}
    metrics["mrr@10"] = round(rr_sum / n, 4)
    return metrics


def plan_cpu_safe_batches(total_rows: int, max_batch_rows: int = 900) -> List[tuple[int, int]]:
    """Split workloads for CPU-slot models (embeddinggemma-300m) to stay under BigQuery's 2,500 CPU-sec cap."""
    if total_rows <= 0 or max_batch_rows <= 0:
        raise ValueError("total_rows and max_batch_rows must be positive")
    batches = []
    start = 0
    while start < total_rows:
        end = min(start + max_batch_rows, total_rows)
        batches.append((start, end))
        start = end
    return batches
