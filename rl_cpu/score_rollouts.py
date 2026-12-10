"""Fill `rewards` in a rollout file with your Lec27 verifier, and print calibration stats.
Run from your lab/ folder:

  python3 score_rollouts.py --env env/my_env.py --tasks data/tasks.jsonl --rollouts r0_raw.jsonl --out r0.jsonl

Several shard files can be merged:  --rollouts r0_a.jsonl r0_b.jsonl
"""
import argparse
import collections
import json

from render_tasks import load_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    env = load_env(a.env)
    tasks = {t["task_id"]: t for t in (json.loads(l) for l in open(a.tasks) if l.strip())}
    rows = [json.loads(l) for p in a.rollouts for l in open(p) if l.strip()]

    k_hist = collections.Counter()
    by_tier = collections.defaultdict(list)
    for r in rows:
        t = tasks[r["task_id"]]
        r["rewards"] = [float(env.reward(c, t)[0]) for c in r["completions"]]
        k = sum(x > 0.5 for x in r["rewards"])
        k_hist[k] += 1
        by_tier[t.get("tier")].append(sum(r["rewards"]) / len(r["rewards"]))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    G = len(rows[0]["completions"]) if rows else 0
    n = len(rows)
    zero = k_hist[0] + k_hist[G]
    print(f"{n} tasks -> {a.out}")
    print("k histogram:", dict(sorted(k_hist.items())))
    print(f"zero-variance fraction (k=0 or k={G}): {zero / max(n, 1):.1%}"
          + ("   <-- > 60%: add a few-shot block to the shared prefix or retune tiers" if zero / max(n, 1) > 0.6 else ""))
    print(f"mean reward: {sum(sum(r['rewards']) for r in rows) / max(1, n * G):.3f}")
    for tier in sorted(by_tier, key=lambda x: (x is None, x)):
        v = by_tier[tier]
        print(f"  tier {tier}: {len(v)} tasks, pass rate {sum(v) / len(v):.3f}")


if __name__ == "__main__":
    main()
