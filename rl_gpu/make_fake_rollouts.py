"""SMOKE-TEST DATA ONLY (laptop CPU). Writes a rollout file in the agreed format
using a tiny HF model, so you can test prepass/train scripts before your
friend's real llama.cpp rollouts arrive. Never use this for real training.

  python make_fake_rollouts.py --model Qwen/Qwen2.5-0.5B-Instruct --n_tasks 4 --out fake_r0.jsonl
"""
import argparse
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n_tasks", type=int, default=4)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--max_new", type=int, default=24)
ap.add_argument("--out", default="fake_r0.jsonl")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model).eval()
rng = random.Random(0)
with open(a.out, "w") as f:
    for t in range(a.n_tasks):
        msgs = [{"role": "user", "content": f"Write an SQL query that counts rows in table t{t}."}]
        p_ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
        if isinstance(p_ids, dict) or hasattr(p_ids, "input_ids"):
            p_ids = p_ids["input_ids"]
        p_ids = list(p_ids)
        comps, toks, lps = [], [], []
        for g in range(a.G):
            ids = torch.tensor([p_ids])
            out_t, out_lp = [], []
            with torch.no_grad():
                for _ in range(a.max_new):
                    logits = model(ids).logits[0, -1].float()
                    lp = torch.log_softmax(logits, -1)
                    y = torch.multinomial(lp.exp(), 1).item()
                    out_t.append(y); out_lp.append(lp[y].item())
                    ids = torch.cat([ids, torch.tensor([[y]])], 1)
                    if y == tok.eos_token_id:
                        break
            toks.append(out_t); lps.append(out_lp); comps.append(tok.decode(out_t))
        rewards = [float("SELECT" in c.upper() and rng.random() > 0.3) for c in comps]
        f.write(json.dumps({"task_id": f"fake{t}", "model": a.model, "temperature": 1.0, "max_tokens": a.max_new,
                            "completions": comps, "prompt_token_ids": p_ids, "token_ids": toks,
                            "behavior_logprobs": lps, "rewards": rewards,
                            "sampler": {"model_file": "HF-fake", "quantization": "none", "round": 0,
                                        "seed": 0, "settings": "T=1 top_k=0 top_p=1 min_p=0"}}) + "\n")
print("wrote", a.out)
