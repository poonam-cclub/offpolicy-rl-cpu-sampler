"""C3 part 2: our DPO loss vs TRL on 8 fixture pairs with a tiny model (CPU).

    python tests/c3_trl_compare.py --model sshleifer/tiny-gpt2      # or any tiny causal LM you have

It computes sequence log-probs of 8 (prompt, chosen, rejected) fixtures under a
"policy" (tiny model with a small random perturbation) and a "reference"
(the unperturbed tiny model), then feeds the SAME numbers to our dpo_loss and
to TRL's DPOTrainer.dpo_loss. TRL is used only here, as a reference.
If your TRL version's internals differ, use Lec27/train/dpo_sql.py to get
TRL's loss on these fixtures and compare to the number printed as `ours`.
"""
import argparse
import copy
import os
import sys
import types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import collate, to_completion_aligned, token_logprobs  # noqa: E402
from losses import dpo_loss  # noqa: E402

FIXTURES = [
    ("List all students.", "SELECT * FROM students;", "SELECT students;"),
    ("Count courses.", "SELECT COUNT(*) FROM courses;", "COUNT courses;"),
    ("Names of faculty.", "SELECT name FROM faculty;", "SELECT * faculty name;"),
    ("Rooms in block A.", "SELECT room FROM rooms WHERE block='A';", "SELECT room WHERE A;"),
    ("Max credits.", "SELECT MAX(credits) FROM courses;", "SELECT credits MAX;"),
    ("Students in CSE.", "SELECT * FROM students WHERE dept='CSE';", "FROM students CSE;"),
    ("Distinct depts.", "SELECT DISTINCT dept FROM students;", "SELECT dept dept;"),
    ("Order by name.", "SELECT * FROM students ORDER BY name;", "ORDER students;"),
]


def seq_lp(model, tok, prompts, comps):
    items = [{"prompt_ids": tok(p)["input_ids"], "comp_ids": tok(c, add_special_tokens=False)["input_ids"]}
             for p, c in zip(prompts, comps)]
    ids, att, _ = collate(items, tok.pad_token_id, "cpu")
    lp, m = to_completion_aligned(token_logprobs(model, ids, att), items)
    return (lp * m).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sshleifer/tiny-gpt2")
    ap.add_argument("--beta", type=float, default=0.1)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    ref = AutoModelForCausalLM.from_pretrained(args.model).eval()
    pol = copy.deepcopy(ref)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.02 * torch.randn_like(p))

    P, C, R = zip(*FIXTURES)
    with torch.no_grad():
        pc, pr = seq_lp(pol, tok, P, C), seq_lp(pol, tok, P, R)
        rc, rr = seq_lp(ref, tok, P, C), seq_lp(ref, tok, P, R)
    ours, _ = dpo_loss(pc, pr, rc, rr, args.beta)
    same, _ = dpo_loss(rc, rr, rc, rr, args.beta)
    print(f"ours={ours.item():.6f}   at pi=pi_ref: {same.item():.6f} (log 2 = 0.693147)")

    try:
        from trl import DPOTrainer
        fake = types.SimpleNamespace(beta=args.beta, loss_type="sigmoid", label_smoothing=0.0,
                                     reference_free=False, f_divergence_type="reverse_kl",
                                     f_alpha_divergence_coef=1.0, use_weighting=False,
                                     accelerator=types.SimpleNamespace(device="cpu"),
                                     args=types.SimpleNamespace(rpo_alpha=None, loss_type="sigmoid"))
        out = DPOTrainer.dpo_loss(fake, pc, pr, rc, rr)
        trl_loss = out[0].mean().item()
        diff = abs(trl_loss - ours.item())
        print(f"trl ={trl_loss:.6f}   |diff|={diff:.2e}  ->", "PASS" if diff < 1e-4 else "FAIL")
    except Exception as e:  # TRL internals vary by version
        print(f"TRL comparison not run automatically ({type(e).__name__}: {e}).\n"
              "Run Lec27/train/dpo_sql.py on these fixtures and compare with `ours`.")


if __name__ == "__main__":
    main()
