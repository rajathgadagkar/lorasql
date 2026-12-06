"""Pluggable Text-to-SQL model backends for head-to-head evaluation."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from lorasql.dataset import SCHEMAS, EvalExample
from lorasql.lora import LoRAConfig, LoRASQLSpecialist

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_sql(raw: str) -> str:
    cleaned = raw.strip()
    match = _SQL_FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    return cleaned.rstrip(";").strip()


class SQLBackend(ABC):
    """Abstract interface for a Text-to-SQL generator."""

    name: str
    estimated_cost_per_1k_usd: float = 0.0

    @abstractmethod
    def generate_sql(self, schema: str, question: str) -> str:
        """Generate a SQLite query for the given schema and natural-language question."""


class BaseUntrainedBackend(SQLBackend):
    """Frozen base model prior to LoRA fine-tuning (baseline before adaptation)."""

    name = "base-untrained"
    estimated_cost_per_1k_usd = 0.0

    def __init__(self, model: LoRASQLSpecialist) -> None:
        self.model = model

    def generate_sql(self, schema: str, question: str) -> str:
        return self.model.predict(schema, question)


class LoRASpecialistBackend(SQLBackend):
    """LoRA fine-tuned specialist model (local CPU, sub-millisecond latency, $0 API cost)."""

    name = "lora-specialist"
    estimated_cost_per_1k_usd = 0.0

    def __init__(self, model: LoRASQLSpecialist) -> None:
        self.model = model

    def generate_sql(self, schema: str, question: str) -> str:
        return self.model.predict(schema, question)


class RuleBaselineBackend(SQLBackend):
    """Simple keyword-matching heuristic baseline (illustrates why naive rules fail on joins)."""

    name = "rule-baseline"
    estimated_cost_per_1k_usd = 0.0

    def generate_sql(self, schema: str, question: str) -> str:
        q = question.lower()
        if schema == "ecommerce":
            if "count" in q and "customer" in q:
                return "SELECT COUNT(*) FROM customers"
            if "enterprise" in q:
                return "SELECT name FROM customers WHERE tier = 'enterprise'"
            if "completed" in q and ("sum" in q or "revenue" in q):
                return "SELECT SUM(amount) FROM orders WHERE status = 'completed'"
            return "SELECT * FROM orders"
        if schema == "university":
            if "cs" in q and "name" in q:
                return "SELECT name FROM students WHERE major = 'CS'"
            if "average gpa" in q or "avg" in q:
                return "SELECT major, AVG(gpa) FROM students GROUP BY major"
            return "SELECT * FROM students"
        if schema == "saas_billing":
            if "sum of seats" in q or "total seats" in q:
                return "SELECT SUM(seats) FROM workspaces"
            if "scale" in q:
                return "SELECT name FROM workspaces WHERE plan = 'scale'"
            return "SELECT * FROM workspaces"
        return "SELECT 1"


class OpenAIBackend(SQLBackend):
    """OpenAI-compatible API backend for frontier model comparison."""

    def __init__(self, model: str | None = None) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.getenv("LORASQL_MODEL") or "gpt-4o-mini"
        self.name = f"openai:{self.model}"
        self.estimated_cost_per_1k_usd = 0.15

    def generate_sql(self, schema: str, question: str) -> str:
        ddl = SCHEMAS[schema].ddl.strip()
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY a valid SQLite SELECT query with no explanation or markdown.",
                },
                {"role": "user", "content": f"Schema:\n{ddl}\n\nQuestion: {question}"},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
        return _strip_sql(str(data["choices"][0]["message"]["content"]))


class OllamaBackend(SQLBackend):
    """Local Ollama backend for comparing open-weight LLMs against the LoRA specialist."""

    def __init__(self, model: str | None = None) -> None:
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.model = model or os.getenv("LORASQL_MODEL") or "qwen2.5-coder:7b"
        self.name = f"ollama:{self.model}"
        self.estimated_cost_per_1k_usd = 0.0

    def generate_sql(self, schema: str, question: str) -> str:
        ddl = SCHEMAS[schema].ddl.strip()
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY a valid SQLite SELECT query with no explanation.",
                },
                {"role": "user", "content": f"Schema:\n{ddl}\n\nQuestion: {question}"},
            ],
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        return _strip_sql(str(data["message"]["content"]))


def build_default_backends(
    train_examples: list[EvalExample],
    requested: list[str],
    lora_config: LoRAConfig | None = None,
) -> tuple[list[SQLBackend], LoRASQLSpecialist]:
    """Instantiate requested backends, training the LoRA specialist on `train_examples` if needed."""
    catalog = sorted({ex.gold_sql for ex in train_examples})
    cfg = lora_config or LoRAConfig()
    base_model = LoRASQLSpecialist(cfg, catalog)
    lora_model = LoRASQLSpecialist(cfg, catalog)
    lora_model.fit(train_examples)
    lora_model.merge_weights()

    backends: list[SQLBackend] = []
    for name in requested:
        key = name.lower().strip()
        if key == "base":
            backends.append(BaseUntrainedBackend(base_model))
        elif key == "rule":
            backends.append(RuleBaselineBackend())
        elif key == "lora":
            backends.append(LoRASpecialistBackend(lora_model))
        elif key == "openai":
            backends.append(OpenAIBackend())
        elif key == "ollama":
            backends.append(OllamaBackend())
        else:
            raise ValueError(
                f"Unknown backend {name!r}. Choose from: base, rule, lora, openai, ollama."
            )
    return backends, lora_model
