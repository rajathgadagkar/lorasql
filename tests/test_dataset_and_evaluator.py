"""Tests for SQLite dataset integrity, failure taxonomy, and LoRA vs baseline evaluation."""

from __future__ import annotations

from lorasql.backends import SQLBackend, build_default_backends
from lorasql.dataset import SCHEMAS, get_eval_split, get_train_split
from lorasql.evaluator import evaluate_backend


class _BrokenBackend(SQLBackend):
    name = "broken-test"

    def generate_sql(self, schema: str, question: str) -> str:
        if schema == "ecommerce":
            return "SELECT * FROM nonexistent_table"
        if schema == "university":
            return "SELEC BROKEN SYNTAX"
        return ""


def test_all_gold_sql_queries_execute_cleanly() -> None:
    for ex in get_train_split() + get_eval_split():
        conn = SCHEMAS[ex.schema].create_connection()
        try:
            rows = conn.execute(ex.gold_sql).fetchall()
            assert len(rows) > 0, f"Gold SQL returned empty result for {ex.example_id}"
        finally:
            conn.close()


def test_failure_taxonomy_classifies_errors() -> None:
    eval_split = get_eval_split()
    summary = evaluate_backend(_BrokenBackend(), eval_split)
    assert summary.valid_sql_rate == 0.0
    assert summary.execution_accuracy == 0.0
    assert summary.failure_breakdown["schema_hallucination"] == 6
    assert summary.failure_breakdown["syntax_error"] == 6
    assert summary.failure_breakdown["empty_output"] == 6


def test_lora_specialist_outperforms_baselines_on_heldout_eval() -> None:
    train_split = get_train_split()
    eval_split = get_eval_split()
    backends, _ = build_default_backends(train_split, ["base", "rule", "lora"])
    summaries = {b.name: evaluate_backend(b, eval_split) for b in backends}

    assert summaries["lora-specialist"].valid_sql_rate == 1.0
    assert summaries["lora-specialist"].execution_accuracy >= 0.85
    assert (
        summaries["lora-specialist"].execution_accuracy
        > summaries["rule-baseline"].execution_accuracy
    )
    assert (
        summaries["lora-specialist"].execution_accuracy
        > summaries["base-untrained"].execution_accuracy
    )
