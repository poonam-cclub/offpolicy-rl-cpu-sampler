"""Prepass (GPU, teacher-forced, no sampling).

Computes per-token log pi_old(y_t) and log pi_ref(y_t) for every stored
completion. pi_ref = base model (adapter disabled). pi_old = base (round 1) or
base + round-1 adapter (round 2, pass --adapter).

  python prepass.py --model MODEL --rollouts r0.jsonl --out prepass_r0.pt
  python prepass.py --model MODEL --rollouts r1.jsonl r0.jsonl \
        --adapter runs/b2_r1/adapter --out prepass_r2.pt     # round 2 (fresh + stale)
"""
import argparse
import math
import time

import torch

from common import (collate, load_base, load_rollout_items, load_tokenizer,
                    to_completion_aligned, token_logprobs, batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--adapter", default=None, help="pi_old = base + this adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dry_run", action="store_true", help="2 batches only (CPU smoke test)")
    ap.add_argument("--backend", choices=["bhaskera", "peft"], default="bhaskera")
    args = ap.parse_args()

    t0 = time.time()
    tok = load_tokenizer(args.model)
    if args.backend == "bhaskera":
        import os
        from bhaskera_backend import build_frozen
        model = build_frozen(args.model, os.path.dirname(os.path.abspath(args.out)), args.adapter)
    else:
        model = load_base(args.model)
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    dev = next(model.parameters()).device

    items = load_rollout_items(args.rollouts, tok)
    # sort by length -> less padding
    items.sort(key=lambda it: len(it["prompt_ids"]) + len(it["comp_ids"]))
    print(f"{len(items)} completions from {args.rollouts}", flush=True)

    old, ref = {}, {}
    gaps, n_trunc, n_tok = [], 0, 0
    with torch.no_grad():
        for k, batch in enumerate(batches(items, args.batch)):
            if args.dry_run and k >= 2:
                break
            ids, att, _ = collate(batch, tok.pad_token_id, dev)
            if args.adapter:
                lp_old = token_logprobs(model, ids, att)
                with model.disable_adapter():
                    lp_ref = token_logprobs(model, ids, att)
            else:
                lp_old = lp_ref = token_logprobs(model, ids, att)
            lp_old, m = to_completion_aligned(lp_old, batch)
            lp_ref, _ = to_completion_aligned(lp_ref, batch)
            for b, it in enumerate(batch):
                c = len(it["comp_ids"])
                old[it["key"]] = lp_old[b, :c].cpu().tolist()
                ref[it["key"]] = lp_ref[b, :c].cpu().tolist()
                for lo, lb in zip(old[it["key"]], it["behav"]):
                    g = lo - lb
                    gaps.append(g)
                    n_trunc += g > math.log(2.0)
                    n_tok += 1

    torch.save({"old": old, "ref": ref,
                "meta": {"model": args.model, "adapter": args.adapter, "rollouts": args.rollouts}},
               args.out)
    g = torch.tensor(gaps)
    print(f"saved {len(old)} completions to {args.out}")
    print(f"log(pi_old/mu): mean={g.mean():.4f} std={g.std():.4f} "
          f"|mean|={g.abs().mean():.4f}  frac(>log 2)={n_trunc / max(n_tok, 1):.4f}")
    if g.abs().mean() > 1.0:
        print("WARNING: large gap between pi_old and mu -> check prompt tokens, chat template "
              "and sampler settings (T=1, top_k=0, top_p=1, min_p=0) before training!")
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
