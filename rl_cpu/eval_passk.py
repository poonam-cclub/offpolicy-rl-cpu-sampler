"""Held-out pass@1 / pass@8 (unbiased estimator, Chen et al. 2021) from scored rollout files.

  python3 eval_passk.py --rollouts eval_base.jsonl eval_dpo_r1.jsonl eval_b2_r1.jsonl ... --out passk.md
Each file: sampler output on heldout_tok.jsonl with --G 16, then score_rollouts.py.
"""
import argparse
import json
import os
from math import comb


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", default="passk.md")
    a = ap.parse_args()
    lines = ["| model | tasks | n | pass@1 | pass@8 | pass@1 by tier (1/2/3/4) |", "|---|---|---|---|---|---|"]
    for path in a.rollouts:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        p1, p8, tiers = [], [], {}
        for r in rows:
            n = len(r["rewards"])
            c = sum(x > 0.5 for x in r["rewards"])
            p1.append(pass_at_k(n, c, 1))
            p8.append(pass_at_k(n, c, 8) if n >= 8 else float("nan"))
            tiers.setdefault(r.get("tier"), []).append(p1[-1])
        tier_s = "/".join(f"{sum(v)/len(v):.2f}" for _, v in sorted(tiers.items(), key=lambda x: (x[0] is None, x[0])))
        name = os.path.basename(path).replace(".jsonl", "")
        lines.append(f"| {name} | {len(rows)} | {n} | {sum(p1)/len(p1):.3f} | {sum(p8)/len(p8):.3f} | {tier_s} |")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
