"""SFT warm start: worked traces built from the provided training rows only."""
import argparse, csv, json, math, random, re
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed
from baseline import load_base
from reward import messages, parse_answer

def parts(n):  # 282 -> [200, 80, 2]
    s = str(n)
    return [int(d) * 10 ** (len(s)-i-1) for i, d in enumerate(s) if d != '0'] or [0]

def chain(x, op, y):  # 3760+282=3760+200=3960+80=4040+2=4042, written compactly
    p = parts(y)
    text = f'{x}{op}{y}' if len(p) == 1 else f'{x}{op}{p[0]}'
    for i, v in enumerate(p):
        x = x + v if op == '+' else x - v
        text += f'={x}' + (f'{op}{p[i+1]}' if i+1 < len(p) else '')
    return text, x

def mul(a, b, fine, lines):
    values = []
    for v in parts(b):
        c = a * v
        if fine and a >= 10 and a % 10 and v:
            t, o = a - a % 10, a % 10
            lines.append(f'{a}*{v}={t}*{v}+{o}*{v}={t*v}+{o*v}={c}')
        else:
            lines.append(f'{a}*{v}={c}')
        values.append(c)
    if len(values) == 2:
        text, _ = chain(values[0], '+', values[1]); lines.append(text)
    return a * b

def addsub(x, op, y, lines):
    text, z = chain(x, op, y); lines.append(text); return z

def trace(expr, fine=True):
    e, L = expr.replace(' ', ''), []
    if m := re.fullmatch(r'\((\d+)-(\d+)\)\*(\d+)', e):
        a, b, c = map(int, m.groups()); z = mul(addsub(a, '-', b, L), c, fine, L)
    elif m := re.fullmatch(r'(\d+)\*(\d+)-(\d+)', e):
        a, b, c = map(int, m.groups()); z = addsub(mul(a, b, fine, L), '-', c, L)
    elif m := re.fullmatch(r'(\d+)\+(\d+)\*(\d+)', e):
        a, b, c = map(int, m.groups()); z = addsub(a, '+', mul(b, c, fine, L), L)
    elif m := re.fullmatch(r'(\d+)\*(\d+)', e):
        a, b = map(int, m.groups()); z = mul(a, b, fine, L)
    elif m := re.fullmatch(r'(\d+)([+-])(\d+)', e):
        z = addsub(int(m[1]), m[2], int(m[3]), L)
    else:
        raise ValueError(expr)
    return '\n'.join(L + [f'FINAL: {z}']), z

def targets_report(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= 1_000_000
    return n

@torch.inference_mode()
def evaluate(model, tok, rows, batch=100):
    model.eval(); model.config.use_cache = True
    hit = {}
    for i in range(0, len(rows), batch):
        b = rows[i:i+batch]
        prompts = [tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True) for r in b]
        x = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        y = model.generate(**x, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, t in zip(b, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
            ok = parse_answer(t) == int(r['answer'])
            for k in ('all', r['difficulty']):
                hit.setdefault(k, []).append(ok)
    return {k: sum(v)/len(v) for k, v in hit.items()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('sft'))
    p.add_argument('--rank', type=int, default=2)
    p.add_argument('--targets', nargs='+', default=['q_proj', 'v_proj', 'gate_proj', 'up_proj', 'down_proj'])
    p.add_argument('--trace', choices=['fine', 'coarse'], default='fine')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); set_seed(a.seed); a.output.mkdir(parents=True, exist_ok=True)

    train = list(csv.DictReader(open('train.csv')))
    val = list(csv.DictReader(open('validation.csv')))
    model, tok, _ = load_base()
    data = []
    for r in train:
        text, z = trace(r['expression'], a.trace == 'fine')
        assert z == int(r['answer']), r
        prompt = tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True)
        pi = tok(prompt, add_special_tokens=False).input_ids
        ci = tok(text, add_special_tokens=False).input_ids + [tok.eos_token_id]
        assert len(ci) <= 128, (len(ci), r)
        data.append((pi + ci, [-100]*len(pi) + ci))
    print('longest completion:', max(sum(t != -100 for t in l) for _, l in data))

    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=2*a.rank,
                                             target_modules=a.targets, bias='none'))
    for q in model.parameters():
        if q.requires_grad: q.data = q.data.float()
    n = targets_report(model)

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.01)
    total = a.epochs * math.ceil(len(data) / a.batch)
    warm = total // 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s/warm if s < warm else
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s-warm) / (total-warm))))

    best, history = -1, []
    for epoch in range(1, a.epochs+1):
        model.train(); model.config.use_cache = False
        random.shuffle(data); losses = []
        for i in range(0, len(data), a.batch):
            b = data[i:i+a.batch]; w = max(len(x) for x, _ in b)
            ids = torch.tensor([x + [tok.pad_token_id]*(w-len(x)) for x, _ in b], device='cuda')
            lab = torch.tensor([l + [-100]*(w-len(l)) for _, l in b], device='cuda')
            mask = torch.tensor([[1]*len(x) + [0]*(w-len(x)) for x, _ in b], device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
        rec = {'epoch': epoch, 'loss': sum(losses)/len(losses)}
        if epoch % 5 == 0 or epoch == a.epochs:
            rec.update(evaluate(model, tok, val))
            if rec['all'] > best:
                best = rec['all']
                model.save_pretrained(a.output/'adapter'); tok.save_pretrained(a.output/'adapter')
        history.append(rec); print(rec, flush=True)
        (a.output/'history.json').write_text(json.dumps(history, indent=2))
    (a.output/'stats.json').write_text(json.dumps({'best_val': best, 'trainable_parameters': n, **{k: str(v) for k, v in vars(a).items()}}, indent=2))

if __name__ == '__main__':
    main()
