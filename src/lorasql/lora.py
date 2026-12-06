"""From-scratch Low-Rank Adaptation (LoRA) engine in pure NumPy with AdamW and weight merging."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lorasql.dataset import EvalExample

FloatArray = NDArray[np.float32]
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class LoRAConfig:
    """Hyperparameters for LoRA fine-tuning."""

    feature_dim: int = 512
    hidden_dim: int = 128
    rank: int = 8
    alpha: float = 16.0
    learning_rate: float = 1.5e-2
    weight_decay: float = 1e-4
    epochs: int = 80
    seed: int = 42


@dataclass(frozen=True)
class TrainMetrics:
    """Training telemetry returned after LoRA fine-tuning."""

    initial_loss: float
    final_loss: float
    train_accuracy: float
    total_params: int
    trainable_params: int
    trainable_ratio: float
    epochs: int


class LoRALinear:
    """Linear layer with frozen base weight W0 and trainable low-rank adapters A, B.

    Computes: y = x @ W0^T + (alpha / rank) * (x @ A^T) @ B^T
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        seed: int = 42,
    ) -> None:
        if rank <= 0 or rank > min(in_features, out_features):
            raise ValueError(f"Invalid LoRA rank {rank} for shape ({out_features}, {in_features}).")
        rng = np.random.default_rng(seed)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = float(alpha / rank)

        # Frozen base weights W0 (never updated during LoRA fine-tuning)
        base_std = float(1.0 / np.sqrt(in_features))
        self.w0: FloatArray = rng.normal(0.0, base_std, size=(out_features, in_features)).astype(
            np.float32
        )

        # LoRA factors: A initialized with small Gaussian, B initialized to strictly zero
        # so delta_W = B @ A == 0 at step 0 (Hu et al., 2021)
        self.lora_a: FloatArray = rng.normal(0.0, 0.05, size=(rank, in_features)).astype(np.float32)
        self.lora_b: FloatArray = np.zeros((out_features, rank), dtype=np.float32)

        # AdamW state for A and B
        self._m_a: FloatArray = np.zeros_like(self.lora_a)
        self._v_a: FloatArray = np.zeros_like(self.lora_a)
        self._m_b: FloatArray = np.zeros_like(self.lora_b)
        self._v_b: FloatArray = np.zeros_like(self.lora_b)
        self._step = 0
        self._merged = False

    @property
    def total_params(self) -> int:
        return int(self.w0.size + self.lora_a.size + self.lora_b.size)

    @property
    def trainable_params(self) -> int:
        return int(self.lora_a.size + self.lora_b.size)

    def forward(self, x: FloatArray) -> FloatArray:
        if self._merged:
            return np.asarray(x @ self.w0.T, dtype=np.float32)
        base_out = x @ self.w0.T
        lora_out = (x @ self.lora_a.T) @ self.lora_b.T
        return np.asarray(base_out + self.scaling * lora_out, dtype=np.float32)

    def backward_and_step(
        self,
        x: FloatArray,
        grad_out: FloatArray,
        lr: float,
        weight_decay: float = 1e-4,
    ) -> FloatArray:
        """Compute exact gradients w.r.t. A, B, and x; update A and B via AdamW."""
        # Forward intermediates: h = x @ A^T
        h = x @ self.lora_a.T  # (N, rank)
        grad_b = self.scaling * (grad_out.T @ h)  # (out, rank)
        grad_h = self.scaling * (grad_out @ self.lora_b)  # (N, rank)
        grad_a = grad_h.T @ x  # (rank, in)

        # Gradient flowing back to input x uses effective weight W0 + s * B @ A
        w_eff = self.w0 + self.scaling * (self.lora_b @ self.lora_a)
        grad_x = np.asarray(grad_out @ w_eff, dtype=np.float32)

        # AdamW update on A and B (W0 stays strictly frozen)
        self._step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1**self._step
        bc2 = 1.0 - beta2**self._step

        for param, grad, m, v in (
            (self.lora_a, grad_a, self._m_a, self._v_a),
            (self.lora_b, grad_b, self._m_b, self._v_b),
        ):
            m[:] = beta1 * m + (1.0 - beta1) * grad
            v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / bc1
            v_hat = v / bc2
            param[:] = param * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)

        return grad_x

    def merge_weights(self) -> None:
        """Fold (alpha / rank) * B @ A into W0 for zero-overhead inference."""
        if not self._merged:
            self.w0 = np.asarray(
                self.w0 + self.scaling * (self.lora_b @ self.lora_a),
                dtype=np.float32,
            )
            self._merged = True


def _featurize(schema: str, question: str, dim: int) -> FloatArray:
    """Deterministic schema-aware word + bigram hashing encoder with L2 normalization."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(question.lower())
    features: list[tuple[str, float]] = [(f"schema:{schema}", 2.0)]
    for tok in tokens:
        features.append((f"w:{tok}", 1.0))
        features.append((f"sw:{schema}:{tok}", 1.5))
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                features.append((f"c4:{schema}:{tok[i : i + 4]}", 0.5))
    for a, b in zip(tokens, tokens[1:], strict=False):
        features.append((f"bi:{a}_{b}", 1.4))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 63) == 0) else -1.0
        vec[idx] += np.float32(sign * weight)

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= np.float32(norm)
    return vec


def _softmax(logits: FloatArray) -> FloatArray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return np.asarray(exp_x / np.sum(exp_x, axis=-1, keepdims=True), dtype=np.float32)


class LoRASQLSpecialist:
    """Two-layer MLP with frozen base projections and trainable LoRA adapters for Text-to-SQL."""

    def __init__(
        self,
        config: LoRAConfig,
        sql_catalog: list[str],
        sql_schemas: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.sql_catalog = list(sql_catalog)
        self.sql_schemas: dict[str, str] = dict(sql_schemas) if sql_schemas else {}
        self.fc1 = LoRALinear(
            in_features=config.feature_dim,
            out_features=config.hidden_dim,
            rank=config.rank,
            alpha=config.alpha,
            seed=config.seed,
        )
        self.fc2 = LoRALinear(
            in_features=config.hidden_dim,
            out_features=len(self.sql_catalog),
            rank=min(config.rank, len(self.sql_catalog)),
            alpha=config.alpha,
            seed=config.seed + 1,
        )

    @property
    def total_params(self) -> int:
        return self.fc1.total_params + self.fc2.total_params

    @property
    def trainable_params(self) -> int:
        return self.fc1.trainable_params + self.fc2.trainable_params

    def forward_logits(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        h_pre = self.fc1.forward(x)
        h = np.maximum(h_pre, np.float32(0.0))  # ReLU
        logits = self.fc2.forward(h)
        return logits, h

    def predict(self, schema: str, question: str, constrain_schema: bool = True) -> str:
        x = _featurize(schema, question, self.config.feature_dim)[None, :]
        logits, _ = self.forward_logits(x)
        scores = logits[0].copy()
        if constrain_schema and self.sql_schemas:
            for i, sql in enumerate(self.sql_catalog):
                if self.sql_schemas.get(sql) != schema:
                    scores[i] = np.float32(-1e9)
        idx = int(np.argmax(scores))
        return self.sql_catalog[idx]

    def fit(self, train_examples: list[EvalExample]) -> TrainMetrics:
        """Fine-tune ONLY the LoRA adapters (A, B) while keeping base weights W0 frozen."""
        for ex in train_examples:
            self.sql_schemas[ex.gold_sql] = ex.schema
        sql_to_idx = {sql: i for i, sql in enumerate(self.sql_catalog)}
        x_mat = np.stack(
            [_featurize(ex.schema, ex.question, self.config.feature_dim) for ex in train_examples],
            axis=0,
        )
        y_idx = np.array([sql_to_idx[ex.gold_sql] for ex in train_examples], dtype=np.int64)
        n = x_mat.shape[0]

        initial_loss = 0.0
        final_loss = 0.0

        for epoch in range(self.config.epochs):
            logits, h = self.forward_logits(x_mat)
            probs = _softmax(logits)
            loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_idx], 1e-9, 1.0))))
            if epoch == 0:
                initial_loss = loss
            final_loss = loss

            # Cosine learning rate schedule
            cosine = 0.5 * (1.0 + np.cos(np.pi * epoch / max(self.config.epochs, 1)))
            lr = float(self.config.learning_rate * (0.1 + 0.9 * cosine))

            grad_logits = probs.copy()
            grad_logits[np.arange(n), y_idx] -= 1.0
            grad_logits /= np.float32(n)

            grad_h = self.fc2.backward_and_step(
                h, grad_logits, lr=lr, weight_decay=self.config.weight_decay
            )
            grad_h_pre = np.where(h > 0.0, grad_h, np.float32(0.0)).astype(np.float32)
            self.fc1.backward_and_step(
                x_mat, grad_h_pre, lr=lr, weight_decay=self.config.weight_decay
            )

        final_logits, _ = self.forward_logits(x_mat)
        preds = np.argmax(final_logits, axis=-1)
        train_acc = float(np.mean(preds == y_idx))

        return TrainMetrics(
            initial_loss=round(initial_loss, 4),
            final_loss=round(final_loss, 4),
            train_accuracy=round(train_acc, 4),
            total_params=self.total_params,
            trainable_params=self.trainable_params,
            trainable_ratio=round(self.trainable_params / max(self.total_params, 1), 4),
            epochs=self.config.epochs,
        )

    def merge_weights(self) -> None:
        self.fc1.merge_weights()
        self.fc2.merge_weights()

    def save_adapter(self, path: Path) -> None:
        """Save ONLY the lightweight LoRA adapter tensors (A, B) + metadata."""
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "config": self.config.__dict__,
                "sql_catalog": self.sql_catalog,
                "sql_schemas": self.sql_schemas,
            }
        )
        np.savez(
            path,
            fc1_a=self.fc1.lora_a,
            fc1_b=self.fc1.lora_b,
            fc2_a=self.fc2.lora_a,
            fc2_b=self.fc2.lora_b,
            metadata=np.array(meta),
        )

    @classmethod
    def load_adapter(cls, path: Path) -> LoRASQLSpecialist:
        """Reconstruct base weights deterministically and attach saved LoRA adapter weights."""
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["metadata"].item()))
        config = LoRAConfig(**meta["config"])
        model = cls(
            config=config,
            sql_catalog=list(meta["sql_catalog"]),
            sql_schemas=dict(meta.get("sql_schemas", {})),
        )
        model.fc1.lora_a = np.asarray(data["fc1_a"], dtype=np.float32)
        model.fc1.lora_b = np.asarray(data["fc1_b"], dtype=np.float32)
        model.fc2.lora_a = np.asarray(data["fc2_a"], dtype=np.float32)
        model.fc2.lora_b = np.asarray(data["fc2_b"], dtype=np.float32)
        return model
