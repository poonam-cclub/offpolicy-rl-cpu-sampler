"""Shared helpers: rollout loading, model loading (LoRA / QLoRA), and
teacher-forced per-token log-probs."""
import json
import os
import random

import torch


# ------------------------------------------------------------------ data
def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def prompt_ids_of(row, tokenizer):
    """Exact prompt tokens the CPU sampler saw. Prefer `prompt_token_ids`;
    fall back to a fully templated `prompt` string (see DATA_SPEC.md)."""
    if row.get("prompt_token_ids"):
        return list(row["prompt_token_ids"])
    if row.get("prompt") is not None:
        return tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
    raise KeyError(f"row {row.get('task_id')} has neither prompt_token_ids nor prompt")


def key_of(tag, task_id, i):
    return f"{tag}::{task_id}::{i}"


def load_rollout_items(paths, tokenizer, max_new=384):
    """Flatten several rollout files; the file's basename is part of each key,
    so round-0 (stale) and round-1 (fresh) rows of the same task stay distinct.
    Use the SAME file names for prepass and training."""
    items = []
    for p in paths:
        items += flatten_rollouts(read_jsonl(p), tokenizer, max_new, tag=os.path.basename(p))
    return items


def flatten_rollouts(rows, tokenizer, max_new=384, tag="r"):
    """One dict per completion: key, prompt ids, completion ids, behaviour
    logprobs, reward, task_id, index, group id."""
    out = []
    for row in rows:
        p = prompt_ids_of(row, tokenizer)
        for i, (ids, blp) in enumerate(zip(row["token_ids"], row["behavior_logprobs"])):
            assert len(ids) == len(blp), f"{row['task_id']}#{i}: token/logprob length mismatch"
            if len(ids) == 0:
                continue
            out.append({
                "key": key_of(tag, row["task_id"], i), "group": f"{tag}::{row['task_id']}",
                "task_id": row["task_id"], "i": i,
                "prompt_ids": p, "comp_ids": list(ids)[:max_new],
                "behav": list(blp)[:max_new], "reward": float(row["rewards"][i]),
            })
    return out


def batches(items, size, shuffle=False, seed=0):
    items = list(items)
    if shuffle:
        random.Random(seed).shuffle(items)
    for k in range(0, len(items), size):
        yield items[k:k + size]


# ----------------------------------------------------------------- model
def load_tokenizer(model_id):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(model_id, qlora=False, device=None):
    from transformers import AutoModelForCausalLM
    kw = {"attn_implementation": "sdpa"}
    if qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
    except TypeError:  # older transformers on a laptop
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw)
    if not qlora:
        model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model


def add_lora(model, r=16, alpha=32, dropout=0.05, targets="all-linear",
             init_adapter=None, qlora=False, grad_ckpt=False):
    """Attach a trainable LoRA adapter (new, or continue from init_adapter)."""
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    elif grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        tm = targets if targets == "all-linear" else [t.strip() for t in targets.split(",")]
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                         target_modules=tm, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def describe_lora_targets(model, path):
    """Record which modules the adapter actually trains (MoE/SSM question)."""
    names = sorted({n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if "lora_A" in n})
    with open(path, "w") as f:
        f.write("\n".join(names) + "\n")
    return names


# ------------------------------------------------- teacher-forced logprobs
def collate(items, pad_id, device):
    """Right-pad prompt+completion. Returns input_ids, attention mask,
    completion mask aligned to *targets* (positions 1..L-1), and helpers to
    map completion tokens back to per-item lists."""
    seqs = [it["prompt_ids"] + it["comp_ids"] for it in items]
    L = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    cmask = torch.zeros((B, L - 1), dtype=torch.float32)
    for b, (s, it) in enumerate(zip(seqs, items)):
        ids[b, :len(s)] = torch.tensor(s)
        att[b, :len(s)] = 1
        p, c = len(it["prompt_ids"]), len(it["comp_ids"])
        cmask[b, p - 1:p - 1 + c] = 1.0   # target index t-1 predicts token t
    return ids.to(device), att.to(device), cmask.to(device)


def token_logprobs(model, ids, att, temperature=1.0):
    """log softmax(logits / T)[y_t] for every target position: [B, L-1]."""
    out = model(input_ids=ids, attention_mask=att)
    logits = out.logits[:, :-1, :].float()
    if temperature != 1.0:
        logits = logits / temperature
    lp = torch.log_softmax(logits, dim=-1)
    return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def to_completion_aligned(full, items):
    """Slice the [B, L-1] tensor down to completion tokens and right-pad to
    [B, Tc]; returns (tensor, mask)."""
    B = full.shape[0]
    Tc = max(len(it["comp_ids"]) for it in items)
    out = full.new_zeros((B, Tc))
    mask = full.new_zeros((B, Tc))
    for b, it in enumerate(items):
        p, c = len(it["prompt_ids"]), len(it["comp_ids"])
        out[b, :c] = full[b, p - 1:p - 1 + c]
        mask[b, :c] = 1.0
    return out, mask


def pad_lists(lists, device, value=0.0):
    T = max(len(x) for x in lists)
    t = torch.full((len(lists), T), value, dtype=torch.float32)
    for b, x in enumerate(lists):
        t[b, :len(x)] = torch.tensor(x, dtype=torch.float32)
    return t.to(device)


# --------------------------------------------------------------- logging
class MetricLog:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "a")

    def log(self, **kw):
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)
