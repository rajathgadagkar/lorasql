"""End-to-end tests for the lorasql CLI."""

from __future__ import annotations

import json
from pathlib import Path

from lorasql.cli import main


def test_cli_train_query_export_and_eval(tmp_path: Path, capsys: object) -> None:
    adapter = tmp_path / "lora.npz"
    assert main(["train", "--rank", "8", "--epochs", "60", "--output", str(adapter)]) == 0
    assert adapter.exists()

    assert (
        main(
            [
                "query",
                "--schema",
                "ecommerce",
                "--question",
                "What is the total count of customers?",
                "--adapter",
                str(adapter),
            ]
        )
        == 0
    )

    data_dir = tmp_path / "data"
    assert main(["export-data", "--output", str(data_dir)]) == 0
    assert (data_dir / "train.jsonl").exists()
    assert (data_dir / "eval.jsonl").exists()

    _ = capsys.readouterr()  # type: ignore[attr-defined]
    assert main(["eval", "--backends", "base,rule,lora", "--format", "json"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert len(payload) == 3
    lora_row = next(r for r in payload if r["backend"] == "lora-specialist")
    assert lora_row["execution_accuracy"] >= 0.85
