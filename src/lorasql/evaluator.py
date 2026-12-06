"""Execution-verified SQLite evaluation harness with latency, cost, and failure taxonomy."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lorasql.backends import SQLBackend
from lorasql.dataset import SCHEMAS, EvalExample


@dataclass(frozen=True)
class EvalCaseResult:
    example_id: str
    schema: str
    difficulty: str
    predicted_sql: str
    valid_sql: bool
    execution_match: bool
    latency_ms: float
    failure_category: str | None


@dataclass(frozen=True)
class BackendSummary:
    backend: str
    total_cases: int
    valid_sql_rate: float
    execution_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    est_cost_per_1k_usd: float
    failure_breakdown: dict[str, int]
    cases: list[EvalCaseResult]


def _normalize_value(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 4)
    return val


def _normalize_rows(rows: list[tuple[Any, ...]], order_sensitive: bool) -> list[tuple[Any, ...]]:
    normalized = [tuple(_normalize_value(cell) for cell in row) for row in rows]
    if not order_sensitive:
        normalized.sort(key=lambda r: tuple(str(x) for x in r))
    return normalized


def _execute_sql(schema_name: str, sql: str) -> tuple[bool, list[tuple[Any, ...]], str]:
    if not sql.strip():
        return False, [], "empty_output"
    conn = SCHEMAS[schema_name].create_connection()
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
        return True, rows, ""
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "no such table" in msg or "no such column" in msg:
            return False, [], "schema_hallucination"
        return False, [], "syntax_error"
    except sqlite3.Error:
        return False, [], "syntax_error"
    finally:
        conn.close()


def _classify_mismatch(pred_sql: str, gold_sql: str) -> str:
    pred_upper = pred_sql.upper()
    gold_upper = gold_sql.upper()
    agg_keywords = ("COUNT(", "SUM(", "AVG(", "GROUP BY")
    if any((kw in gold_upper) != (kw in pred_upper) for kw in agg_keywords):
        return "wrong_aggregation"
    return "wrong_filter_or_join"


def evaluate_backend(backend: SQLBackend, eval_examples: list[EvalExample]) -> BackendSummary:
    """Evaluate a Text-to-SQL backend by executing every predicted query in SQLite."""
    results: list[EvalCaseResult] = []
    latencies: list[float] = []
    failures: Counter[str] = Counter()

    for ex in eval_examples:
        t0 = time.perf_counter()
        pred_sql = backend.generate_sql(ex.schema, ex.question)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        gold_ok, gold_rows, _ = _execute_sql(ex.schema, ex.gold_sql)
        if not gold_ok:
            raise RuntimeError(f"Ground-truth SQL failed for {ex.example_id}: {ex.gold_sql}")

        pred_ok, pred_rows, err_cat = _execute_sql(ex.schema, pred_sql)
        if not pred_ok:
            failures[err_cat] += 1
            results.append(
                EvalCaseResult(
                    example_id=ex.example_id,
                    schema=ex.schema,
                    difficulty=ex.difficulty,
                    predicted_sql=pred_sql,
                    valid_sql=False,
                    execution_match=False,
                    latency_ms=round(latency_ms, 3),
                    failure_category=err_cat,
                )
            )
            continue

        matched = _normalize_rows(pred_rows, ex.order_sensitive) == _normalize_rows(
            gold_rows, ex.order_sensitive
        )
        fail_cat: str | None = None
        if not matched:
            fail_cat = _classify_mismatch(pred_sql, ex.gold_sql)
            failures[fail_cat] += 1

        results.append(
            EvalCaseResult(
                example_id=ex.example_id,
                schema=ex.schema,
                difficulty=ex.difficulty,
                predicted_sql=pred_sql,
                valid_sql=True,
                execution_match=matched,
                latency_ms=round(latency_ms, 3),
                failure_category=fail_cat,
            )
        )

    n = max(len(results), 1)
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

    return BackendSummary(
        backend=backend.name,
        total_cases=len(results),
        valid_sql_rate=round(sum(1 for r in results if r.valid_sql) / n, 4),
        execution_accuracy=round(sum(1 for r in results if r.execution_match) / n, 4),
        p50_latency_ms=round(p50, 3),
        p95_latency_ms=round(p95, 3),
        est_cost_per_1k_usd=backend.estimated_cost_per_1k_usd,
        failure_breakdown=dict(sorted(failures.items())),
        cases=results,
    )


def format_eval_summaries(summaries: list[BackendSummary], output_format: str = "markdown") -> str:
    """Format head-to-head backend evaluation summaries as Markdown or JSON."""
    if output_format == "json":
        return json.dumps([asdict(s) for s in summaries], indent=2)

    lines = [
        "| Backend | Valid SQL | Execution Accuracy (EX) | p50 Latency | p95 Latency | Est. Cost / 1K | Top Failure Mode |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for s in summaries:
        top_fail = (
            max(s.failure_breakdown.items(), key=lambda kv: kv[1])[0]
            if s.failure_breakdown
            else "none"
        )
        lines.append(
            f"| `{s.backend}` | {s.valid_sql_rate:.1%} | **{s.execution_accuracy:.1%}** | "
            f"{s.p50_latency_ms:.3f} ms | {s.p95_latency_ms:.3f} ms | "
            f"${s.est_cost_per_1k_usd:.2f} | `{top_fail}` |"
        )
    return "\n".join(lines)
