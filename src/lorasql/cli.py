"""Command-line interface for lorasql."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from lorasql import __version__
from lorasql.backends import build_default_backends
from lorasql.dataset import (
    SCHEMAS,
    export_instruction_jsonl,
    get_eval_split,
    get_train_split,
)
from lorasql.evaluator import evaluate_backend, format_eval_summaries
from lorasql.lora import LoRAConfig, LoRASQLSpecialist


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lorasql",
        description="Domain-specific LoRA fine-tuning & execution-verified Text-to-SQL eval harness.",
    )
    parser.add_argument("--version", action="version", version=f"lorasql {__version__}")

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # `lorasql train`
    tr = subparsers.add_parser(
        "train", help="Fine-tune a LoRA adapter on the Text-to-SQL training split."
    )
    tr.add_argument("--rank", type=int, default=8, help="LoRA rank r (default: 8).")
    tr.add_argument("--alpha", type=float, default=16.0, help="LoRA scaling alpha (default: 16.0).")
    tr.add_argument("--epochs", type=int, default=80, help="Training epochs (default: 80).")
    tr.add_argument("--lr", type=float, default=1.5e-2, help="AdamW learning rate.")
    tr.add_argument("--seed", type=int, default=42, help="Random seed.")
    tr.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/lora_adapter.npz"),
        help="Output path for the lightweight LoRA adapter weights.",
    )

    # `lorasql eval`
    ev = subparsers.add_parser("eval", help="Run the execution-verified SQLite evaluation harness.")
    ev.add_argument(
        "--backends",
        type=str,
        default="base,rule,lora",
        help="Comma-separated backends to compare (base,rule,lora,openai,ollama).",
    )
    ev.add_argument("--rank", type=int, default=8, help="LoRA rank r for the specialist backend.")
    ev.add_argument(
        "--epochs", type=int, default=80, help="Training epochs for the specialist backend."
    )
    ev.add_argument(
        "--format", dest="output_format", choices=["markdown", "json"], default="markdown"
    )

    # `lorasql query`
    qr = subparsers.add_parser(
        "query", help="Generate and execute SQL for a natural-language question."
    )
    qr.add_argument("--schema", choices=sorted(SCHEMAS.keys()), required=True)
    qr.add_argument("--question", type=str, required=True)
    qr.add_argument("--adapter", type=Path, default=None, help="Path to a saved LoRA adapter .npz.")

    # `lorasql export-data`
    ex = subparsers.add_parser(
        "export-data", help="Export instruction-tuning JSONL for PEFT/QLoRA."
    )
    ex.add_argument(
        "--output", type=Path, default=Path("data"), help="Output directory for JSONL files."
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.subcommand == "train":
        train_split = get_train_split()
        catalog = sorted({e.gold_sql for e in train_split})
        cfg = LoRAConfig(
            rank=args.rank,
            alpha=args.alpha,
            epochs=args.epochs,
            learning_rate=args.lr,
            seed=args.seed,
        )
        model = LoRASQLSpecialist(cfg, catalog)
        metrics = model.fit(train_split)
        model.save_adapter(args.output)

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Metric", style="bold cyan", no_wrap=True)
        table.add_column("Value")
        table.add_row("LoRA Config", f"rank={cfg.rank}, alpha={cfg.alpha}, epochs={cfg.epochs}")
        table.add_row(
            "Trainable Params",
            f"{metrics.trainable_params:,} / {metrics.total_params:,} ({metrics.trainable_ratio:.2%})",
        )
        table.add_row(
            "Cross-Entropy Loss", f"{metrics.initial_loss:.4f} -> {metrics.final_loss:.4f}"
        )
        table.add_row("Train Accuracy", f"{metrics.train_accuracy:.1%}")
        table.add_row("Adapter Saved", str(args.output))
        console.print(Panel(table, title="[bold]lorasql LoRA Fine-Tuning[/]", border_style="green"))
        return 0

    if args.subcommand == "eval":
        train_split = get_train_split()
        eval_split = get_eval_split()
        requested = [b.strip() for b in args.backends.split(",") if b.strip()]
        cfg = LoRAConfig(rank=args.rank, epochs=args.epochs)
        backends, _ = build_default_backends(train_split, requested, lora_config=cfg)
        summaries = [evaluate_backend(b, eval_split) for b in backends]
        print(format_eval_summaries(summaries, output_format=args.output_format))
        return 0

    if args.subcommand == "query":
        if args.adapter is not None and args.adapter.exists():
            model = LoRASQLSpecialist.load_adapter(args.adapter)
        else:
            train_split = get_train_split()
            catalog = sorted({e.gold_sql for e in train_split})
            model = LoRASQLSpecialist(LoRAConfig(), catalog)
            model.fit(train_split)
        model.merge_weights()
        sql = model.predict(args.schema, args.question)
        conn = SCHEMAS[args.schema].create_connection()
        try:
            rows = conn.execute(sql).fetchall()
        finally:
            conn.close()
        console.print(
            Panel(Syntax(sql, "sql", theme="monokai"), title="Generated SQL", border_style="cyan")
        )
        console.print(
            Panel(str(rows), title=f"SQLite Execution Result ({args.schema})", border_style="green")
        )
        return 0

    if args.subcommand == "export-data":
        train_path, eval_path = export_instruction_jsonl(args.output)
        console.print(f"[bold green]Exported[/] `{train_path}` and `{eval_path}`.")
        return 0

    return 1
