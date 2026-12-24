"""Break-even estimator for BigQuery AI.IF / AI.CLASSIFY (MINIMIZE_COST) vs raw AI.GENERATE."""
from __future__ import annotations
from typing import Dict


MIN_DISTILLATION_ROWS = 1300


def estimate_managed_ai_cost(
    row_count: int,
    avg_input_tokens: int = 180,
    llm_cost_per_1k_rows_usd: float = 0.27,
    distill_fixed_overhead_usd: float = 1.85,
    distilled_inference_per_1k_rows_usd: float = 0.018,
) -> Dict[str, object]:
    if row_count <= 0:
        raise ValueError("row_count must be positive")
    raw_generate_usd = (row_count / 1000.0) * llm_cost_per_1k_rows_usd * (avg_input_tokens / 180.0)
    if row_count < MIN_DISTILLATION_ROWS:
        return {
            "row_count": row_count,
            "distillation_triggered": False,
            "raw_ai_generate_usd": round(raw_generate_usd, 4),
            "minimize_cost_mode_usd": round(raw_generate_usd, 4),
            "recommended_mode": "STANDARD_LLM (below 1,300-row distillation minimum)",
        }
    opt_usd = distill_fixed_overhead_usd + (row_count / 1000.0) * distilled_inference_per_1k_rows_usd
    savings_pct = round(((raw_generate_usd - opt_usd) / raw_generate_usd) * 100.0, 2) if raw_generate_usd > 0 else 0.0
    rec = "MINIMIZE_COST" if opt_usd < raw_generate_usd else "STANDARD_LLM (overhead exceeds batch savings)"
    return {
        "row_count": row_count,
        "distillation_triggered": True,
        "raw_ai_generate_usd": round(raw_generate_usd, 4),
        "minimize_cost_mode_usd": round(opt_usd, 4),
        "savings_pct": savings_pct,
        "recommended_mode": rec,
    }
