"""Render Lec27 tasks to exact prompt token ids for the sampler (and the trainer).

Run from your Lec27 lab/ folder so the env finds its databases:
  python3 render_tasks.py --env env/my_env.py --tasks data/tasks.jsonl --split train \
      --hf ~/models/llama32-1b-hf --out tasks_train_tok.jsonl

prompt = HF chat template applied to env.render_prompt(task), with add_generation_prompt=True
and a FIXED date_string (Llama 3.x puts today's date in the system header otherwise, which would
change the prompt from day to day). prefix_len = longest common token prefix of all tasks
(system prompt + schema), which the sampler prefills once and keeps resident (A1).
"""
import argparse
import importlib.util
import json
import os
import sys


def load_env(path):
    path = os.path.abspath(path)
    for p in (os.path.dirname(path), os.path.dirname(os.path.dirname(path)), os.getcwd()):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("rl_env", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", default="train", help="train | heldout | all")
    ap.add_argument("--hf", required=True, help="HF checkpoint dir (same one you converted to GGUF)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--date_string", default="26 Jul 2024")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(a.hf))
    env = load_env(a.env)
    tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
    if a.split != "all":
        tasks = [t for t in tasks if t.get("split") == a.split]
    tasks.sort(key=lambda t: (t.get("tier", 0), str(t["task_id"])))
    if a.limit:
        # spread the limit over tiers instead of taking only tier 1
        step = max(1, len(tasks) // a.limit)
        tasks = tasks[::step][:a.limit]

    rows = []
    for t in tasks:
        msgs = env.render_prompt(t)
        if isinstance(msgs, str):
            msgs = [{"role": "user", "content": msgs}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                       date_string=a.date_string)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        rows.append({"task_id": t["task_id"], "split": t.get("split"), "tier": t.get("tier"),
                     "prompt_token_ids": ids, "prompt_text": text})

    P = len(rows[0]["prompt_token_ids"])
    for r in rows[1:]:
        P = min(P, lcp(rows[0]["prompt_token_ids"], r["prompt_token_ids"]))
    for r in rows:
        r["prefix_len"] = P
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lens = [len(r["prompt_token_ids"]) for r in rows]
    print(f"{len(rows)} tasks -> {a.out}; prompt tokens mean {sum(lens)/len(lens):.0f}, "
          f"shared prefix {P} tokens ({P / (sum(lens)/len(lens)):.0%} of a prompt)")
    print("first prompt:\n" + rows[0]["prompt_text"][:1500])


if __name__ == "__main__":
    main()
