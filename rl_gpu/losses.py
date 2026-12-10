"""Part B losses, written from scratch (no TRL).

All functions take per-token log-prob tensors of shape [B, T] plus a 0/1 mask
of the same shape (1 = completion token), so the same code runs on a real LM
and on the toy tensors in tests/.
"""
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- B1: DPO
def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.1):
    """Inputs are *sequence* log-probs, shape [B] (sum over completion tokens).

    L = -log sigmoid( beta * [(pi_c - ref_c) - (pi_r - ref_r)] )
    Returns loss (scalar) and a dict of metrics: loss, margin, accuracy.
    """
    chosen_reward = beta * (pol_chosen - ref_chosen)
    rejected_reward = beta * (pol_rejected - ref_rejected)
    logits = chosen_reward - rejected_reward
    loss = -F.logsigmoid(logits).mean()
    metrics = {
        "loss": loss.item(),
        "margin": logits.mean().item(),                     # implicit reward margin
        "accuracy": (logits > 0).float().mean().item(),    # preference accuracy
        "chosen_reward": chosen_reward.mean().item(),
        "rejected_reward": rejected_reward.mean().item(),
    }
    return loss, metrics


# ------------------------------------------------- B2: off-policy clipped PG
def group_advantages(rewards, eps=1e-6, std_norm=True):
    """rewards: [G] tensor for one task. A_i = (r_i - mean) / (std + eps).
    std_norm=False gives the Dr. GRPO variant (ablation)."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    a = r - r.mean()
    if std_norm:
        a = a / (r.std(unbiased=False) + eps)
    return a


def pg_loss(logp_new, logp_old, logp_behav, logp_ref, adv, mask,
            clip_eps=0.2, trunc_c=2.0, kl_beta=0.02, naive=False,
            n_tokens_total=None):
    """Off-policy clipped policy gradient (B2) or its naive ablation.

    logp_new   [B,T]  log pi_theta(y_t)   (requires grad)
    logp_old   [B,T]  log pi_old(y_t)     (teacher-forced prepass, no grad)
    logp_behav [B,T]  log mu(y_t)         (from the CPU rollout file)
    logp_ref   [B,T]  log pi_ref(y_t)     (for the k3 KL term)
    adv        [B]    group-normalised advantage per completion
    mask       [B,T]  1 on completion tokens
    naive=True : w_t = 1 and pi_old := mu  (ignores the sampler mismatch)
    n_tokens_total: sum_i |y_i| over the whole optimizer step (for grad-accum);
                    defaults to mask.sum() of this micro-batch.
    """
    mask = mask.float()
    if n_tokens_total is None:
        n_tokens_total = mask.sum().clamp(min=1.0)

    if naive:
        anchor = logp_behav
        w = torch.ones_like(logp_new)
    else:
        anchor = logp_old
        # w_t = sg[ min(pi_old / mu, C) ]
        w = torch.exp(logp_old - logp_behav).clamp(max=trunc_c).detach()

    log_ratio = logp_new - anchor.detach()
    rho = torch.exp(log_ratio)
    A = adv.unsqueeze(1).to(rho.dtype)
    unclipped = rho * A
    clipped = torch.clamp(rho, 1 - clip_eps, 1 + clip_eps) * A
    surrogate = torch.min(unclipped, clipped)
    pg_term = -(w * surrogate * mask).sum() / n_tokens_total

    # k3 estimator of KL(pi_theta || pi_ref): r - 1 - log r, r = pi_ref / pi_theta
    log_r = (logp_ref.detach() - logp_new)
    k3 = torch.exp(log_r) - 1 - log_r
    kl_term = (k3 * mask).sum() / n_tokens_total
    loss = pg_term + kl_beta * kl_term

    with torch.no_grad():
        m = mask.bool()
        is_clipped = ((A > 0) & (rho > 1 + clip_eps)) | ((A < 0) & (rho < 1 - clip_eps))
        raw_w = torch.exp(logp_old - logp_behav)
        n = m.sum().clamp(min=1)
        metrics = {
            "pg_loss": pg_term.item(),
            "kl": ((k3 * mask).sum() / n).item(),
            "clip_frac": (is_clipped & m).sum().item() / n.item(),
            "mean_w": (w * mask).sum().item() / n.item(),
            "trunc_frac": ((raw_w > trunc_c) & m).sum().item() / n.item(),
            "mean_rho": (rho * mask).sum().item() / n.item(),
            "n_tok": n.item(),
        }
    return loss, metrics


def reinforce_loss(logp_new, adv, mask, n_tokens_total=None):
    """REINFORCE with group baseline, token-mean. Used only by check C4."""
    mask = mask.float()
    if n_tokens_total is None:
        n_tokens_total = mask.sum().clamp(min=1.0)
    return -(adv.unsqueeze(1) * logp_new * mask).sum() / n_tokens_total
