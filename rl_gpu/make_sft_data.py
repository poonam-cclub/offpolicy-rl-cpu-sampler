"""Rejection-sampling SFT data for Bhaskera: verifier-correct rollouts -> chatml rows."""
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--rollouts", nargs="+", required=True)
ap.add_argument("--lab", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per_task", type=int, default=2)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.expanduser(a.lab), "env"))
from sqlkit import load_tasks, render_prompt
tasks = {t["task_id"]: t for t in load_tasks()}
rows, n, used = [], 0, 0
for p in a.rollouts:
    for line in open(p):
        if not line.strip(): continue
        r = json.loads(line); t = tasks.get(r["task_id"])
        if t is None or t.get("split") != "train": continue
        n += 1
        good = []
        for c, s in zip(r["completions"], r["rewards"]):
            if s > 0.5 and c.strip() and c not in good: good.append(c)
        good = sorted(good, key=len)[:a.per_task]
        used += bool(good)
        rows += [{"messages": render_prompt(t) + [{"role": "assistant", "content": c}]} for c in good]
with open(a.out, "w") as f:
    for row in rows: f.write(json.dumps(row) + "\n")
print(f"{len(rows)} SFT rows from {used}/{n} tasks with >=1 correct completion -> {a.out}")
