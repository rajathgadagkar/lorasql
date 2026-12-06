"""lorasql: Domain-specific LoRA fine-tuning and execution-verified Text-to-SQL eval harness."""

from lorasql.dataset import SCHEMAS, EvalExample, SchemaSpec, get_eval_split, get_train_split
from lorasql.evaluator import BackendSummary, EvalCaseResult, evaluate_backend
from lorasql.lora import LoRAConfig, LoRALinear, LoRASQLSpecialist, TrainMetrics

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BackendSummary",
    "EvalCaseResult",
    "EvalExample",
    "LoRAConfig",
    "LoRALinear",
    "LoRASQLSpecialist",
    "SCHEMAS",
    "SchemaSpec",
    "TrainMetrics",
    "evaluate_backend",
    "get_eval_split",
    "get_train_split",
]
