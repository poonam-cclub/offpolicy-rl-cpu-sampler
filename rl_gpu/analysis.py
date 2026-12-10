"""Analysis Q1/Q2 + required training-curve plots (CPU, needs matplotlib).

  python analysis.py gap    --rollouts r0.jsonl --prepass prepass_r0.pt --out plots
  python analysis.py ess    --rollouts r0.jsonl --prepass prepass_r2.pt --out plots
  python analysis.py curves --runs runs/dpo_r1 runs/b2_r1 runs/naive_r1 --out plots
"""
import argparse
import json
import math
import os

import torch

from common import key_of, read_jsonl


def per_token_pairs(rollout_paths, prepass_paths):
    old = {}
    for p in prepass_paths:
        old.update(torch.load(p)["old"])
    seqs = []
    for path in rollout_paths:
        tag = os.path.basename(path)
        for row in read_jsonl(path):
            for i, blp in enumerate(row["behavior_logprobs"]):
                k = key_of(tag, row["task_id"], i)
                if k in old and len(blp):
                    seqs.append((torch.tensor(old[k][:len(blp)]), torch.tensor(blp[:len(old[k])])))
    return seqs


def cmd_gap(a):
    seqs = per_token_pairs(a.rollouts, a.prepass)
    g = torch.cat([o - b for o, b in seqs])
    stats = {"n_tokens": g.numel(), "mean": g.mean().item(), "std": g.std().item(),
             "abs_mean": g.abs().mean().item(), "p01": g.quantile(0.01).item(), "p99": g.quantile(0.99).item(),
             "frac_truncated_at_C": (g > math.log(a.trunc_c)).float().mean().item(), "C": a.trunc_c}
    print(json.dumps(stats, indent=2))
    json.dump(stats, open(os.path.join(a.out, "gap_stats.json"), "w"), indent=2)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    plt.hist(g.clamp(-3, 3).numpy(), bins=200, log=True, color="#4a6fa5")
    plt.axvline(math.log(a.trunc_c), color="#c0392b", ls="--", label=f"log C = {math.log(a.trunc_c):.2f}")
    plt.xlabel(r"per-token $\log(\pi_{old}/\mu)$  (clamped to ±3)")
    plt.ylabel("tokens (log scale)")
    plt.title(f"Quantization gap, {stats['frac_truncated_at_C']:.2%} tokens truncated")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "logratio_hist.png"), dpi=150)


def cmd_ess(a):
    seqs = per_token_pairs(a.rollouts, a.prepass)
    logW = torch.tensor([(o - b).sum().item() for o, b in seqs])
    W = torch.exp(logW - logW.max())                       # scale-free
    ess = (W.sum() ** 2 / (W ** 2).sum()).item()
    # per-token truncated weights stay usable:
    tok_w = torch.cat([torch.exp(o - b).clamp(max=a.trunc_c) for o, b in seqs])
    tok_ess = (tok_w.sum() ** 2 / (tok_w ** 2).sum()).item() / tok_w.numel()
    res = {"N": len(seqs), "ESS": ess, "ESS_frac": ess / max(len(seqs), 1),
           "token_level_truncated_ESS_frac": tok_ess,
           "logW_mean": logW.mean().item(), "logW_std": logW.std().item()}
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(a.out, "ess.json"), "w"), indent=2)


def cmd_curves(a):
    import matplotlib.pyplot as plt
    runs = {os.path.basename(r.rstrip("/")): [json.loads(l) for l in open(os.path.join(r, "metrics.jsonl"))]
            for r in a.runs}
    panels = [("loss", "DPO loss"), ("margin", "DPO margin"), ("accuracy", "DPO pref. accuracy"),
              ("clip_frac", "B2 clip fraction"), ("mean_w", "B2 mean $w_t$"), ("kl", "KL (k3) to ref")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (key, title) in zip(axes.flat, panels):
        for name, rows in runs.items():
            pts = [(r["step"], r[key]) for r in rows if r.get("event") == "step" and key in r]
            if pts:
                ax.plot(*zip(*pts), label=name)
        ax.set_title(title); ax.set_xlabel("step")
        if ax.lines:
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "training_curves.png"), dpi=150)
    for name, rows in runs.items():
        d = [r for r in rows if r.get("event") == "data"]
        if d:
            print(name, json.dumps(d[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gap", "ess", "curves"])
    ap.add_argument("--rollouts", nargs="*", default=[])
    ap.add_argument("--prepass", nargs="*", default=[])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--trunc_c", type=float, default=2.0)
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"gap": cmd_gap, "ess": cmd_ess, "curves": cmd_curves}[a.cmd](a)


if __name__ == "__main__":
    main()
