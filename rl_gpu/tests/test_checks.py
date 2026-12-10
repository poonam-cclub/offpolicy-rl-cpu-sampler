"""Correctness checks C2-C4 (CPU, seconds). Run before ANY GPU job:

    python -m pytest -q tests/test_checks.py      # or: python tests/test_checks.py
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from losses import dpo_loss, group_advantages, pg_loss, reinforce_loss  # noqa: E402

REWARDS = torch.tensor([0.1, 0.3, 0.2, 0.9, 0.4])   # action 3 is best
MU = F.softmax(torch.tensor([2.0, 1.0, 0.5, -1.0, 0.0]), -1)  # sampler puts little mass on it
BEST = 3


# ------------------------------------------------------------------ C2
def test_c2_bandit_pg_converges_offpolicy():
    torch.manual_seed(0)
    theta = torch.zeros(5, requires_grad=True)
    theta_ref = theta.detach().clone()
    opt = torch.optim.Adam([theta], lr=0.05)
    n_tasks, G = 8, 8
    for rnd in range(200):                         # rounds: pi_old fixed within a round
        logp_old_all = F.log_softmax(theta.detach(), -1)
        acts = torch.multinomial(MU, n_tasks * G, replacement=True).view(n_tasks, G)
        rew = torch.bernoulli(REWARDS[acts])      # noisy verifier
        adv = torch.cat([group_advantages(r) for r in rew])
        a = acts.reshape(-1)
        for _ in range(2):                        # 2 passes per round
            logp_new = F.log_softmax(theta, -1)[a].unsqueeze(1)
            loss, m = pg_loss(logp_new,
                              logp_old_all[a].unsqueeze(1),
                              torch.log(MU)[a].unsqueeze(1),
                              F.log_softmax(theta_ref, -1)[a].unsqueeze(1),
                              adv, torch.ones_like(logp_new))
            opt.zero_grad(); loss.backward(); opt.step()
    p = F.softmax(theta.detach(), -1)
    print("C2 PG final policy:", [round(x, 3) for x in p.tolist()])
    assert p.argmax().item() == BEST and p[BEST] > 0.4, p


def test_c2_bandit_dpo_prefers_best():
    torch.manual_seed(0)
    theta = torch.zeros(5, requires_grad=True)
    ref = F.log_softmax(theta.detach().clone(), -1)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(300):
        a = torch.multinomial(MU, 64, replacement=True).view(32, 2)
        keep = REWARDS[a[:, 0]] != REWARDS[a[:, 1]]
        a = a[keep]
        c = torch.where(REWARDS[a[:, 0]] > REWARDS[a[:, 1]], a[:, 0], a[:, 1])
        r = torch.where(REWARDS[a[:, 0]] > REWARDS[a[:, 1]], a[:, 1], a[:, 0])
        lp = F.log_softmax(theta, -1)
        loss, _ = dpo_loss(lp[c], lp[r], ref[c], ref[r], beta=0.5)
        opt.zero_grad(); loss.backward(); opt.step()
    p = F.softmax(theta.detach(), -1)
    print("C2 DPO final policy:", [round(x, 3) for x in p.tolist()])
    assert p.argmax().item() == BEST


# ------------------------------------------------------------------ C3
def test_c3_dpo_is_log2_at_init():
    x = torch.randn(8) * 10
    y = torch.randn(8) * 10
    loss, m = dpo_loss(x, y, x.clone(), y.clone(), beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6
    assert abs(m["margin"]) < 1e-6


def test_c3_dpo_matches_closed_form():
    torch.manual_seed(1)
    pc, pr, rc, rr = (torch.randn(8) * 5 for _ in range(4))
    beta = 0.1
    loss, _ = dpo_loss(pc, pr, rc, rr, beta)
    expect = sum(math.log(1 + math.exp(-beta * ((a - c) - (b - d))))
                 for a, b, c, d in zip(pc.tolist(), pr.tolist(), rc.tolist(), rr.tolist())) / 8
    assert abs(loss.item() - expect) < 1e-5
    # The TRL DPOTrainer comparison on a tiny model is in tests/c3_trl_compare.py


# ------------------------------------------------------------------ C4
def test_c4_onpolicy_limit_equals_reinforce():
    torch.manual_seed(2)
    B, T, V = 6, 7, 11
    logits = torch.randn(B, T, V, requires_grad=True)
    toks = torch.randint(0, V, (B, T))
    mask = torch.ones(B, T)
    mask[1, 5:] = 0; mask[4, 3:] = 0              # ragged lengths
    adv = group_advantages(torch.tensor([1., 0., 1., 0., 0., 1.]))

    def logp():
        return F.log_softmax(logits, -1).gather(-1, toks.unsqueeze(-1)).squeeze(-1)

    lp = logp()
    same = lp.detach()                             # mu = pi_old = pi_theta
    loss_pg, m = pg_loss(lp, same, same, same, adv, mask, kl_beta=0.0)
    assert m["clip_frac"] == 0.0
    g_pg = torch.autograd.grad(loss_pg, logits)[0]

    loss_rf = reinforce_loss(logp(), adv, mask)
    g_rf = torch.autograd.grad(loss_rf, logits)[0]
    err = (g_pg - g_rf).abs().max().item()
    print(f"C4 max |grad diff| = {err:.2e}")
    assert err < 1e-6


def test_naive_differs_when_mu_differs():
    """Sanity: with mu != pi_old the B2 and naive losses must differ."""
    torch.manual_seed(3)
    lp = torch.randn(4, 5)
    beh = lp + 0.3 * torch.randn(4, 5)
    adv = torch.tensor([1., -1., 0.5, -0.5])
    m = torch.ones(4, 5)
    a, _ = pg_loss(lp.clone().requires_grad_(), lp, beh, lp, adv, m)
    b, _ = pg_loss(lp.clone().requires_grad_(), lp, beh, lp, adv, m, naive=True)
    assert abs(a.item() - b.item()) > 1e-4


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"all {len(fns)} checks passed")
