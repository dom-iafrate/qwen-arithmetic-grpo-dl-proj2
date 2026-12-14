import csv
import json
import time
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed
)
from peft import LoraConfig, get_peft_model
from reward import messages

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PARAMETER_CAP = 1_000_000


class ArithmeticSFTDataset(Dataset):
    def __init__(self, csv_path, tokenizer):
        self.examples = []

        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        for row in rows:
            # Use EXACTLY the professor's inference prompt.
            prompt = tokenizer.apply_chat_template(
                messages(row["expression"]),
                tokenize=False,
                add_generation_prompt=True
            )

            # Use only the provided training answer.
            answer = f"FINAL: {int(row['answer'])}"

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False
            )["input_ids"]

            answer_ids = tokenizer(
                answer,
                add_special_tokens=False
            )["input_ids"]

            answer_ids.append(tokenizer.eos_token_id)

            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids

            if len(input_ids) > 256:
                raise ValueError("Example exceeds 256 tokens")

            self.examples.append({
                "input_ids": input_ids,
                "labels": labels
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class CompletionCollator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, examples):
        max_len = max(len(x["input_ids"]) for x in examples)

        ids = []
        labels = []
        masks = []

        for example in examples:
            n = len(example["input_ids"])
            pad = max_len - n

            ids.append(
                example["input_ids"] + [self.pad_id] * pad
            )
            labels.append(
                example["labels"] + [-100] * pad
            )
            masks.append(
                [1] * n + [0] * pad
            )

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="sft_run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required")

    set_seed(args.seed)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        padding_side="right"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        attn_implementation="sdpa"
    )

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none"
    )

    model = get_peft_model(model, lora_config)

    # Keep trainable LoRA weights in FP32.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    n_trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", n_trainable, flush=True)

    assert 0 < n_trainable <= PARAMETER_CAP

    dataset = ArithmeticSFTDataset(
        "train.csv",
        tokenizer
    )

    print("Training examples:", len(dataset), flush=True)
    assert len(dataset) == 1800

    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="linear",
        logging_steps=10,
        logging_first_step=True,
        save_strategy="epoch",
        save_total_limit=6,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
        report_to="none",
        seed=args.seed
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=CompletionCollator(tokenizer)
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    adapter_dir = output / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    history = trainer.state.log_history

    (output / "history.json").write_text(
        json.dumps(history, indent=2)
    )

    stats = {
        "method": "SFT",
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "trainable_parameters": n_trainable,
        "training_seconds": elapsed,
        "peak_gpu_gib":
            torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed
    }

    (output / "stats.json").write_text(
        json.dumps(stats, indent=2)
    )

    print("\nSFT COMPLETE", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    print("Adapter saved to:", adapter_dir, flush=True)


if __name__ == "__main__":
    main()
