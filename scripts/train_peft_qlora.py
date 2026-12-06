"""Production QLoRA (4-bit NF4 + PEFT + TRL) recipe for fine-tuning Qwen2.5-Coder on GPU.

Install optional GPU dependencies first:
    pip install torch transformers peft bitsandbytes trl datasets

Export dataset first:
    lorasql export-data --output data/

Run fine-tuning:
    python scripts/train_peft_qlora.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --data data/train.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a small coder LLM on Text-to-SQL with QLoRA."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen-sql-qlora"))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    # Lazy imports so core `lorasql` stays lightweight and CPU-friendly
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    dataset = load_dataset("json", data_files=str(args.data), split="train")

    def format_sample(row: dict[str, str]) -> str:
        return (
            f"### Instruction:\n{row['instruction']}\n\n{row['input']}\n\n### SQL:\n{row['output']}"
        )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        peft_config=lora_cfg,
        formatting_func=format_sample,
        args=SFTConfig(
            output_dir=str(args.output_dir),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
        ),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    print(f"Saved QLoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
