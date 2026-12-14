import argparse
import csv
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import set_seed
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

from baseline import load_base
from reward import messages, arithmetic_reward

CAP = 1_000_000


def train(args):
    set_seed(args.seed)

    # Load the SAME required base model.
    base_model, tokenizer, bf16 = load_base()

    # Continue the SFT adapter instead of creating a new one.
    model = PeftModel.from_pretrained(
        base_model,
        args.sft_adapter,
        is_trainable=True
    )

    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    n = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", n, flush=True)
    assert 0 < n <= CAP

    with open(args.data, newline="") as f:
        rows = list(csv.DictReader(f))

    dataset = Dataset.from_list([
        {
            "prompt": messages(row["expression"]),
            "answer": int(row["answer"])
        }
        for row in rows
    ])

    config = GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_prompt_length=128,
        max_completion_length=64,
        learning_rate=args.lr,
        temperature=0.9,
        top_p=1.0,
        top_k=None,
        beta=0.02,
        loss_type="grpo",
        num_iterations=1,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
        use_vllm=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed
    )

    trainer = GRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        reward_funcs=arithmetic_reward,
        train_dataset=dataset
    )

    print("Starting GRPO from SFT adapter...", flush=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    args.output.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(args.output / "adapter"))

    tokenizer.save_pretrained(
        str(args.output / "adapter")
    )

    (args.output / "history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2)
    )

    stats = {
        "method": "SFT + GRPO",
        "starting_adapter": str(args.sft_adapter),
        "steps": args.steps,
        "learning_rate": args.lr,
        "trainable_parameters": n,
        "training_seconds": elapsed,
        "peak_gpu_gib":
            torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed
    }

    (args.output / "stats.json").write_text(
        json.dumps(stats, indent=2)
    )

    print("\nGRPO COMPLETE", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sft-adapter",
        type=Path,
        default=Path("sft_run/adapter")
    )

    parser.add_argument(
        "--data",
        default="train.csv"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sft_grpo_run")
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=150
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()
    train(args)
