"""B1: DPO with our own loss.

Pairs come either from mine_pairs.py output (--pairs) or are built directly
from the rollout file's token ids (--pairs_from_rollouts, length-matched).

Round 1:  python train_dpo.py --model M --pairs_from_rollouts r0.jsonl --out runs/dpo_r1
Round 2:  python train_dpo.py --model M --pairs_from_rollouts r1.jsonl \
              --init_adapter runs/dpo_r1/adapter --ref init --out runs/dpo_r2
          (--ref init = round-1 policy as reference; --ref base = original model)
pi_ref log-probs are precomputed once at the start (adapter disabled for
--ref base; the untouched initial adapter for --ref init).
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict

import torch

from common import (MetricLog, add_lora, collate, describe_lora_targets, load_base,
                    load_rollout_items, load_tokenizer, prompt_ids_of, read_jsonl,
                    to_completion_aligned, token_logprobs)
from losses import dpo_loss


def pairs_from_rollouts(paths, tok, max_pairs_per_task=4, seed=0):
    """For each task with mixed rewards: pair each best-reward completion with
    the closest-length worst-reward completion, without reuse."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for it in load_rollout_items(paths, tok):
        groups[it["group"]].append(it)
    pairs = []
    for its in groups.values():
        hi = max(it["reward"] for it in its)
        lo = min(it["reward"] for it in its)
        if hi == lo:
            continue
        pos = [it for it in its if it["reward"] == hi]
        neg = [it for it in its if it["reward"] == lo]
        rng.shuffle(pos)
        used = set()
        for p in pos[:max_pairs_per_task]:
            cands = [n for n in neg if n["key"] not in used]
            if not cands:
                break
            n = min(cands, key=lambda x: abs(len(x["comp_ids"]) - len(p["comp_ids"])))
            used.add(n["key"])
            pairs.append({"prompt_ids": p["prompt_ids"], "chosen": p["comp_ids"], "rejected": n["comp_ids"]})
    return pairs


def pairs_from_file(path, tok):
    pairs = []
    for r in read_jsonl(path):
        p = prompt_ids_of(r, tok)
        c = r.get("chosen_token_ids") or tok(r["chosen"], add_special_tokens=False)["input_ids"]
        j = r.get("rejected_token_ids") or tok(r["rejected"], add_special_tokens=False)["input_ids"]
        pairs.append({"prompt_ids": p, "chosen": c, "rejected": j})
    return pairs


def seq_logps(model, pairs, tok, dev):
    """Summed completion log-probs for chosen and rejected: two [B] tensors."""
    items = [{"prompt_ids": p["prompt_ids"], "comp_ids": p[k]} for k in ("chosen", "rejected") for p in pairs]
    ids, att, _ = collate(items, tok.pad_token_id, dev)
    lp, mask = to_completion_aligned(token_logprobs(model, ids, att), items)
    s = (lp * mask).sum(-1)
    n = len(pairs)
    return s[:n], s[n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--pairs_from_rollouts", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=8, help="pairs per optimizer step")
    ap.add_argument("--micro", type=int, default=4, help="pairs per forward pass")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--targets", default="all-linear")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--backend", choices=["bhaskera", "peft"], default="bhaskera")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--init_adapter", default=None)
    ap.add_argument("--ref", choices=["base", "init"], default="base")
    ap.add_argument("--max_minutes", type=float, default=34.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    log = MetricLog(os.path.join(args.out, "metrics.jsonl"))
    tok = load_tokenizer(args.model)

    pairs = pairs_from_file(args.pairs, tok) if args.pairs else pairs_from_rollouts(args.pairs_from_rollouts, tok, seed=args.seed)
    if args.dry_run:
        pairs = pairs[:2 * args.batch]
    log.log(event="data", n_pairs=len(pairs), n_completions_used=2 * len(pairs))
    if not pairs:
        raise SystemExit("no pairs (all groups zero-variance?)")

    if args.backend == "bhaskera":
        from bhaskera_backend import build_policy
        model = build_policy(args.model, args.out, args.r, args.alpha, 0.05, args.targets, args.init_adapter)
    else:
        model = load_base(args.model, qlora=args.qlora)
        model = add_lora(model, args.r, args.alpha, 0.05, args.targets, args.init_adapter,
                         args.qlora, args.grad_ckpt)
    describe_lora_targets(model, os.path.join(args.out, "lora_targets.txt"))
    dev = next(p for p in model.parameters() if p.requires_grad).device

    # ---- precompute pi_ref once
    model.eval()
    with torch.no_grad():
        for k in range(0, len(pairs), args.micro):
            mb = pairs[k:k + args.micro]
            if args.ref == "base":
                with model.disable_adapter():
                    c, r = seq_logps(model, mb, tok, dev)
            else:
                c, r = seq_logps(model, mb, tok, dev)
            for p, ci, ri in zip(mb, c.tolist(), r.tolist()):
                p["ref_c"], p["ref_r"] = ci, ri
    log.log(event="ref_done", minutes=(time.time() - t0) / 60)

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    step, stop = 0, False
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(pairs)
        for s in range(0, len(pairs), args.batch):
            batch = pairs[s:s + args.batch]
            opt.zero_grad(set_to_none=True)
            agg = defaultdict(float)
            for k in range(0, len(batch), args.micro):
                mb = batch[k:k + args.micro]
                c, r = seq_logps(model, mb, tok, dev)
                rc = torch.tensor([p["ref_c"] for p in mb], device=dev)
                rr = torch.tensor([p["ref_r"] for p in mb], device=dev)
                loss, m = dpo_loss(c, r, rc, rr, args.beta)
                (loss * len(mb) / len(batch)).backward()
                for key, v in m.items():
                    agg[key] += v * len(mb) / len(batch)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            log.log(event="step", epoch=epoch, step=step, grad_norm=float(gn),
                    minutes=(time.time() - t0) / 60, **agg)
            if (args.dry_run and step >= 2) or (time.time() - t0) / 60 > args.max_minutes:
                stop = True
                break
        if stop:
            break

    model.save_pretrained(os.path.join(args.out, "adapter"))
    tok.save_pretrained(os.path.join(args.out, "adapter"))
    log.log(event="done", steps=step, minutes=(time.time() - t0) / 60)


if __name__ == "__main__":
    main()
