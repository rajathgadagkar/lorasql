"""Unit tests for the from-scratch NumPy LoRA engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorasql.dataset import get_train_split
from lorasql.lora import LoRAConfig, LoRALinear, LoRASQLSpecialist


def test_lora_zero_init_and_lossless_weight_merge() -> None:
    layer = LoRALinear(in_features=32, out_features=16, rank=4, alpha=8.0, seed=0)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 32)).astype(np.float32)

    # At initialization B == 0, so delta_W == 0
    y_init = layer.forward(x)
    assert np.allclose(y_init, x @ layer.w0.T, atol=1e-6)

    # After an AdamW update, W0 must remain strictly frozen while A, B change
    w0_before = layer.w0.copy()
    grad_out = rng.normal(size=(5, 16)).astype(np.float32)
    layer.backward_and_step(x, grad_out, lr=0.05)
    assert np.array_equal(layer.w0, w0_before)

    # Merging weights must preserve outputs exactly
    y_unmerged = layer.forward(x)
    layer.merge_weights()
    y_merged = layer.forward(x)
    assert np.allclose(y_unmerged, y_merged, atol=1e-5)


def test_lora_specialist_fit_and_adapter_roundtrip(tmp_path: Path) -> None:
    train = get_train_split()
    catalog = sorted({ex.gold_sql for ex in train})
    cfg = LoRAConfig(rank=8, alpha=16.0, epochs=60, seed=42)
    model = LoRASQLSpecialist(cfg, catalog)

    w0_fc1 = model.fc1.w0.copy()
    w0_fc2 = model.fc2.w0.copy()
    metrics = model.fit(train)

    assert metrics.final_loss < metrics.initial_loss * 0.2
    assert metrics.train_accuracy >= 0.95
    assert metrics.trainable_ratio < 0.15
    assert np.array_equal(model.fc1.w0, w0_fc1)
    assert np.array_equal(model.fc2.w0, w0_fc2)

    adapter_path = tmp_path / "adapter.npz"
    model.save_adapter(adapter_path)
    reloaded = LoRASQLSpecialist.load_adapter(adapter_path)

    for ex in train[:10]:
        assert reloaded.predict(ex.schema, ex.question) == model.predict(ex.schema, ex.question)
