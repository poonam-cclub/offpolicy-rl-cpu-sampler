"""B2: off-policy clipped policy gradient with truncated IS (and the naive ablation).

Round 1 (from base):
  python train_pg.py --model M --rollouts r0.jsonl --prepass prepass_r0.pt --out runs/b2_r1
  python train_pg.py --model M --rollouts r0.jsonl --prepass prepass_r0.pt --out runs/naive_r1 --naive
Round 2 (fresh + stale, reweighted to the new pi_old = round-1 policy):
  python train_pg.py --model M --rollouts r1.jsonl r0.jsonl --prepass prepass_r2.pt \
        --init_adapter runs/b2_r1/adapter --out runs/b2_r2
CPU smoke test (required before any GPU job):
  python train_pg.py --model <tiny model> --rollouts r0.jsonl --out runs/smoke --dry_run
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict

import torch

from common import (MetricLog, add_lora, collate, describe_lora_targets, load_base,
                    load_rollout_items, load_tokenizer, pad_lists, to_completion_aligned,
                    token_logprobs)
from losses import group_advantages, pg_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--prepass", nargs="*", default=[], help="prepass .pt file(s) covering all rollouts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--naive", action="store_true", help="w=1, pi_old=mu (required ablation)")
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--trunc_c", type=float, default=2.0)
    ap.add_argument("--kl_beta", type=float, default=0.02)
    ap.add_argument("--no_std_norm", action="store_true", help="Dr. GRPO advantages (ablation)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tasks_per_step", type=int, default=4)
    ap.add_argument("--micro", type=int, default=8, help="sequences per forward pass")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--targets", default="all-linear", help="'all-linear' or comma list, e.g. q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--backend", choices=["bhaskera", "peft"], default="bhaskera")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--init_adapter", default=None)
    ap.add_argument("--max_minutes", type=float, default=34.0, help="save and stop before the 40-min SLURM limit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    log = MetricLog(os.path.join(args.out, "metrics.jsonl"))

    tok = load_tokenizer(args.model)
    items = load_rollout_items(args.rollouts, tok)

    # ---- pi_old / pi_ref per token from the prepass
    old, ref = {}, {}
    for p in args.prepass:
        d = torch.load(p)
        old.update(d["old"]); ref.update(d["ref"])
    missing = [it["key"] for it in items if it["key"] not in old]
    if missing and not (args.dry_run or args.naive):
        raise SystemExit(f"{len(missing)} completions missing from prepass, e.g. {missing[:3]}")
    for it in items:   # dry-run / naive fallback: pi_old = pi_ref = mu
        it["old"] = old.get(it["key"], it["behav"])
        it["ref"] = ref.get(it["key"], it["behav"])

    # ---- group advantages, drop zero-variance groups
    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    kept, n_zero = [], 0
    for g, its in groups.items():
        adv = group_advantages([it["reward"] for it in its], std_norm=not args.no_std_norm)
        if adv.abs().max() < 1e-8:
            n_zero += 1
            continue
        for it, a in zip(its, adv.tolist()):
            it["adv"] = a
        kept.append(its)
    mean_r = sum(it["reward"] for it in items) / max(len(items), 1)
    log.log(event="data", n_groups=len(groups), n_zero_var=n_zero,
            zero_var_frac=n_zero / max(len(groups), 1), n_completions_used=sum(len(k) for k in kept),
            n_completions_total=len(items), mean_train_reward=mean_r)

    # ---- model
    if args.backend == "bhaskera":
        from bhaskera_backend import build_policy
        model = build_policy(args.model, args.out, args.r, args.alpha, 0.05, args.targets, args.init_adapter)
    else:
        model = load_base(args.model, qlora=args.qlora)
        model = add_lora(model, args.r, args.alpha, 0.05, args.targets, args.init_adapter,
                         args.qlora, args.grad_ckpt)
    describe_lora_targets(model, os.path.join(args.out, "lora_targets.txt"))
    model.train()
    dev = next(p for p in model.parameters() if p.requires_grad).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    step = 0
    stop = False
    for epoch in range(args.epochs):
        order = list(range(len(kept)))
        random.Random(args.seed + epoch).shuffle(order)
        for s in range(0, len(order), args.tasks_per_step):
            step_items = [it for gi in order[s:s + args.tasks_per_step] for it in kept[gi]]
            n_tot = float(sum(len(it["comp_ids"]) for it in step_items))
            opt.zero_grad(set_to_none=True)
            agg = defaultdict(float)
            for k in range(0, len(step_items), args.micro):
                mb = step_items[k:k + args.micro]
                ids, att, _ = collate(mb, tok.pad_token_id, dev)
                lp_full = token_logprobs(model, ids, att)
                lp_new, mask = to_completion_aligned(lp_full, mb)
                lp_old = pad_lists([it["old"] for it in mb], dev)
                lp_beh = pad_lists([it["behav"] for it in mb], dev)
                lp_ref = pad_lists([it["ref"] for it in mb], dev)
                adv = torch.tensor([it["adv"] for it in mb], device=dev)
                loss, m = pg_loss(lp_new, lp_old, lp_beh, lp_ref, adv, mask,
                                  args.clip_eps, args.trunc_c, args.kl_beta,
                                  naive=args.naive, n_tokens_total=n_tot)
                loss.backward()
                w = m["n_tok"] / n_tot
                for key in ("kl", "clip_frac", "mean_w", "trunc_frac", "mean_rho"):
                    agg[key] += m[key] * w
                agg["total_loss"] += loss.item()
                agg["pg_loss"] += m["pg_loss"]
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            step += 1
            log.log(event="step", epoch=epoch, step=step, grad_norm=float(gn),
                    minutes=(time.time() - t0) / 60, **agg)
            if args.dry_run and step >= 2:
                stop = True
            if (time.time() - t0) / 60 > args.max_minutes:
                log.log(event="time_limit", step=step)
                stop = True
            if stop:
                break
        if stop:
            break

    model.save_pretrained(os.path.join(args.out, "adapter"))
    tok.save_pretrained(os.path.join(args.out, "adapter"))
    log.log(event="done", steps=step, minutes=(time.time() - t0) / 60)


if __name__ == "__main__":
    main()
