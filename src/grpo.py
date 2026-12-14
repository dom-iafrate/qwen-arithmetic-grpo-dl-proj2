"""GRPO fine-tuning that starts from the SFT adapter."""
import argparse, csv, json, time
from pathlib import Path
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer
from baseline import load_base
from reward import messages, parse_answer, arithmetic_reward, INVALID
from sft import evaluate, targets_report

def shaped_reward(completions, answer, **kwargs):
    out = []
    for c, a in zip(completions, answer):
        pred = parse_answer(c[0]['content'] if isinstance(c, list) else c)
        if pred == INVALID: out.append(0.0); continue
        if pred == int(a): out.append(1.0); continue
        x, y = str(abs(pred))[::-1], str(abs(int(a)))[::-1]
        match = sum(i == j for i, j in zip(x, y)) / max(len(x), len(y))
        out.append(0.1 + 0.3 * match)
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--init', type=Path, default=Path('sft/adapter'))
    p.add_argument('--output', type=Path, default=Path('grpo'))
    p.add_argument('--reward', choices=['binary', 'shaped'], default='binary')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--group', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); set_seed(a.seed); a.output.mkdir(parents=True, exist_ok=True)

    model, tok, bf16 = load_base()
    model = PeftModel.from_pretrained(model, str(a.init), is_trainable=True)
    for q in model.parameters():
        if q.requires_grad: q.data = q.data.float()
    n = targets_report(model)

    # Easy rows rarely produce reward variation, so GRPO skips them.
    rows = [r for r in csv.DictReader(open('train.csv')) if r['difficulty'] != 'easy']
    ds = Dataset.from_list([{'prompt': messages(r['expression']), 'answer': int(r['answer'])} for r in rows])

    # beta=0: with a PEFT model TRL's KL reference is the untrained base, not the SFT model.
    cfg = GRPOConfig(output_dir=str(a.output), max_steps=a.steps, num_generations=a.group,
        per_device_train_batch_size=2*a.group, gradient_accumulation_steps=4,
        max_prompt_length=128, max_completion_length=128, learning_rate=a.lr,
        temperature=a.temperature, top_p=1.0, top_k=None, beta=0.0, loss_type='grpo',
        num_iterations=1, bf16=bf16, fp16=not bf16, max_grad_norm=1.0,
        use_vllm=False, logging_steps=5, save_strategy='no', report_to='none',
        remove_unused_columns=False, seed=a.seed)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, train_dataset=ds,
        reward_funcs=arithmetic_reward if a.reward == 'binary' else shaped_reward)
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.model.save_pretrained(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    val = evaluate(trainer.model, tok, list(csv.DictReader(open('validation.csv'))))
    stats = {'validation': val, 'trainable_parameters': n, 'seconds': time.monotonic()-start,
        'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
        'gpu': torch.cuda.get_device_name(), 'steps': a.steps, 'reward': a.reward, 'seed': a.seed}
    (a.output/'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

if __name__ == '__main__':
    main()
