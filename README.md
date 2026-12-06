# lorasql

[![CI](https://github.com/rajathgadagkar/lorasql/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rajathgadagkar/lorasql/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Type Checked: mypy strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy-lang.org/)
[![Linted with Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)

**Domain-specific LoRA fine-tuning engine and execution-verified Text-to-SQL evaluation harness.**

`lorasql` demonstrates end-to-end ML Engineering for specialized small models: training a **Low-Rank Adaptation (LoRA)** specialist from scratch in pure NumPy (plus a drop-in **PEFT/QLoRA** GPU recipe for `Qwen2.5-Coder-1.5B`) and benchmarking it against baselines and frontier LLMs using **real SQLite execution accuracy**, **p50/p95 latency**, **cost per 1K queries**, and an automated **failure taxonomy**.

---

## Why `lorasql`?

Evaluating Text-to-SQL or structured generation with string metrics (BLEU/ROUGE) hides broken queries, while shipping unbenchmarked frontier LLM calls ignores latency and cost.

`lorasql` pairs **parameter-efficient adaptation** with **deterministic execution-based evaluation**:

1. **From-Scratch LoRA Engine (`src/lorasql/lora.py`):** Implements $W_{\text{eff}} = W_0 + \frac{\alpha}{r} B A$ with strictly frozen base weights $W_0$, zero-initialized $B$ ($\Delta W = 0$ at step 0), exact analytic gradients + AdamW + cosine LR schedule, lightweight adapter-only `.npz` checkpoints, schema-constrained decoding, and **lossless weight merging** (`merge_weights()`) for zero-overhead inference.
2. **Execution-Verified SQLite Harness (`src/lorasql/evaluator.py`):** Executes every predicted SQL query against seeded in-memory SQLite databases across 3 multi-table schemas (`ecommerce`, `university`, `saas_billing`) and compares normalized result sets (order-insensitive unless `ORDER BY` is required).
3. **Automated Failure Taxonomy:** Categorizes every failure into `syntax_error`, `schema_hallucination`, `empty_output`, `wrong_aggregation`, or `wrong_filter_or_join`.
4. **Head-to-Head Cost & Latency Benchmarking:** Compares `base-untrained`, `rule-baseline`, `lora-specialist`, and optional `openai` / local `ollama` backends on the exact same held-out evaluation split.
5. **Production QLoRA Recipe (`scripts/train_peft_qlora.py`):** Exports the dataset to standard instruction-tuning JSONL (`lorasql export-data`) and includes a ready-to-run 4-bit NF4 QLoRA script using `peft`, `bitsandbytes`, and `trl`.

---

## Architecture

```mermaid
flowchart LR
    A["Multi-Schema Dataset\n(ecommerce | university | saas_billing)"] --> B["Train Split (72 pairs)"]
    A --> C["Held-Out Eval Split (18 unseen queries)"]
    B --> D["LoRA Fine-Tuning\n(Frozen W0 + Trainable A, B | 8.48% params)"]
    B --> E["Instruction JSONL Export\n(PEFT / QLoRA GPU Recipe)"]
    D --> F["Merged Adapter\n(W_eff = W0 + alpha/r * B @ A)"]
    C --> G["Execution-Verified SQLite Harness"]
    F --> G
    H["Baselines & LLMs\n(base | rule | OpenAI | Ollama)"] --> G
    G --> I["Metrics Report\n(Valid SQL % | EX % | p50/p95 ms | $/1K | Failure Taxonomy)"]
```

---

## Evaluation Results

Measured with `lorasql eval --backends base,rule,lora --format markdown` on the 18 held-out unseen queries across `ecommerce`, `university`, and `saas_billing`:

| Backend | Valid SQL | Execution Accuracy (EX) | p50 Latency | p95 Latency | Est. Cost / 1K | Top Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `base-untrained` | 27.8% | **5.6%** | 0.069 ms | 0.083 ms | \$0.00 | `schema_hallucination` |
| `rule-baseline` | 100.0% | **38.9%** | 0.001 ms | 0.001 ms | \$0.00 | `wrong_aggregation` |
| `lora-specialist` | 100.0% | **88.9%** | 0.069 ms | 0.096 ms | \$0.00 | `wrong_aggregation` |

### LoRA Training Summary (`rank=8, alpha=16.0, epochs=80`)
- **Trainable Parameters:** `6,288 / 74,128` (**8.48%** of total weights; base matrices $W_0$ remain strictly frozen)
- **Cross-Entropy Loss:** `2.8864 -> 0.0001`
- **Train Accuracy:** `100.0%`
- **Held-out Execution Accuracy Gain:** `+83.3%` over untrained base model (`5.6% -> 88.9%`) and `+50.0%` over keyword heuristics (`38.9% -> 88.9%`) at sub-millisecond CPU latency.

---

## Installation

```bash
git clone https://github.com/rajathgadagkar/lorasql.git
cd lorasql
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> **Requirements:** Python 3.10+, `numpy`, and `rich`.

---

## Quickstart & CLI Usage

### 1. Fine-tune the LoRA adapter and save lightweight weights

```bash
lorasql train --rank 8 --alpha 16 --epochs 80 --output artifacts/lora_adapter.npz
```

### 2. Run the execution-verified SQLite evaluation harness

```bash
# Compare untrained base, rule heuristic, and LoRA specialist
lorasql eval --backends base,rule,lora --format markdown

# Include OpenAI or local Ollama in the same head-to-head table
OPENAI_API_KEY=... lorasql eval --backends base,rule,lora,openai --format markdown
OLLAMA_HOST=http://localhost:11434 lorasql eval --backends lora,ollama --format markdown
```

### 3. Query a live SQLite database with the LoRA specialist

```bash
lorasql query \
  --schema ecommerce \
  --question "Calculate total completed order amount for each customer name." \
  --adapter artifacts/lora_adapter.npz
```

### 4. Export JSONL and run GPU QLoRA fine-tuning (Optional)

```bash
lorasql export-data --output data/
python scripts/train_peft_qlora.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --data data/train.jsonl
```

---

## Project Structure

```text
lorasql/
├── .github/workflows/ci.yml       # Matrix CI (Python 3.10–3.13): ruff, mypy, pytest, evals
├── pyproject.toml                 # Packaging, ruff, mypy --strict, and pytest config
├── scripts/
│   └── train_peft_qlora.py        # 4-bit NF4 QLoRA GPU recipe (PEFT + bitsandbytes + TRL)
├── src/lorasql/
│   ├── lora.py                    # From-scratch LoRALinear, AdamW, weight merging, specialist
│   ├── dataset.py                 # 3 SQLite schemas + train/eval splits + JSONL exporter
│   ├── evaluator.py               # SQLite execution accuracy, latency, cost & failure taxonomy
│   ├── backends.py                # Base, Rule, LoRA, OpenAI-compatible, and Ollama backends
│   └── cli.py                     # CLI entrypoint (`train`, `eval`, `query`, `export-data`)
└── tests/                         # Unit, invariant, dataset integrity & CLI tests
```

---

## Development & Quality Checks

```bash
ruff format --check src tests
ruff check src tests
mypy src/lorasql
pytest -v
lorasql eval --backends base,rule,lora --format markdown
```

---

## Roadmap

- [ ] Rank & alpha hyperparameter sweep CLI (`lorasql sweep --ranks 4,8,16`)
- [ ] Spider / BIRD benchmark adapter for large-scale cross-domain SQLite evaluation
- [ ] GGUF / llama.cpp export pipeline for merged QLoRA adapters
- [ ] Automated PR regression gate failing CI if Execution Accuracy drops

---

## License

MIT License — see [LICENSE](LICENSE) for details.
