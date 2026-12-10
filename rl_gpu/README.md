# GPU side: off-policy RL (DPO + B2) on Param Rudra

Everything the RL lead owns: both losses (written from scratch), checks C2–C4,
the teacher-forced prepass, round-1/round-2 training, analysis Q1–Q2 and the
training-curve plots. The CPU sampler, C1, C5 and evaluation belong to the inference lead
(see `DATA_SPEC.md` for the handover format).

| File | What it does |
|---|---|
| `losses.py` | B1 `dpo_loss`, B2 `pg_loss` (incl. `naive=True`), `group_advantages`, `reinforce_loss` |
| `common.py` | rollout loading, LoRA/QLoRA model loading, teacher-forced per-token log-probs |
| `prepass.py` | log π_old and log π_ref for every stored token (GPU, no sampling) |
| `train_pg.py` | B2 and naive B2 |
| `train_dpo.py` | DPO, with reference = base or the round-1 policy |
| `merge.py` | merge adapter into base (C5 / fallback GGUF path) |
| `analysis.py` | Q1 histogram + truncation fraction, Q2 ESS, training-curve plots |
| `tests/test_checks.py` | C2 (bandit, PG + DPO), C3 (log 2, closed form), C4 (on-policy = REINFORCE) |
| `tests/c3_trl_compare.py` | C3 vs TRL DPOTrainer on 8 fixtures with a tiny model |
| `make_fake_rollouts.py` | **smoke-test data only**, so you can test before real rollouts arrive |
| `slurm/run.sbatch` | 1 GPU, 40 min, reservation `bhaskera`; appends a row to `gpu_budget.csv` |

Why not `bhaskera-train`? Bhaskera currently ships SFT / continual pre-training only; its loop
hard-codes cross-entropy and has no hook for custom losses. These scripts run inside Bhaskera's
installed environment (`master/env.sh`: PyTorch 2.6, transformers, PEFT) and are submitted via SLURM
with the same reservation. (Confirm with the instructor that this is acceptable.)

---

## 0. Laptop (CPU) — before any GPU job

```bash
pip install torch transformers peft matplotlib pytest      # trl only for c3_trl_compare
python tests/test_checks.py                                 # C2, C3, C4 must all PASS
python tests/c3_trl_compare.py --model sshleifer/tiny-gpt2  # C3 vs TRL

# end-to-end smoke test with a tiny model (GPU rule: no job before this passes)
export TINY=Qwen/Qwen2.5-0.5B-Instruct
python make_fake_rollouts.py --model $TINY --n_tasks 4 --out fake_r0.jsonl
python prepass.py   --model $TINY --rollouts fake_r0.jsonl --out fake_pre.pt --dry_run
#   -> mean log(pi_old/mu) should be ~0 here (same fp32 model), which also validates token alignment
python train_pg.py  --model $TINY --rollouts fake_r0.jsonl --prepass fake_pre.pt --out runs/smoke_b2 --dry_run
python train_pg.py  --model $TINY --rollouts fake_r0.jsonl --prepass fake_pre.pt --out runs/smoke_naive --naive --dry_run
python train_dpo.py --model $TINY --pairs_from_rollouts fake_r0.jsonl --out runs/smoke_dpo --dry_run
```

## 1. Cluster setup (login node)

```bash
# from laptop
scp -P 4422 -r rl_gpu ldls-iiitd@paramrudra.iuac.res.in:/scratch/ldls-iiitd/ldls2026/<TEAM>/
ssh -p 4422 ldls-iiitd@paramrudra.iuac.res.in
source /scratch/ldls-iiitd/ldls2026/master/env.sh
cd /scratch/ldls-iiitd/ldls2026/<TEAM>/rl_gpu && mkdir -p logs data runs
export MODEL=meta-llama/Llama-3.2-1B-Instruct     # or tiiuae/Falcon-H1-0.5B-Instruct / ibm-granite/granite-3.1-1b-a400m-instruct
export HF_TOKEN=...                               # Llama is gated
hf download $MODEL
python -c "import peft, bitsandbytes; print('ok')" # QLoRA needs bitsandbytes
```
The account `ldls-iiitd` is **shared by all teams**: always give jobs a team prefix (`-J T7_prepass1`)
and filter with `squeue --me -n ...` / `squeue -o "%.10i %.20j %.2t %.8M"`.

## 2. Round 1 (≈ 65 GPU-min) — after `data/r0.jsonl` arrives

```bash
sbatch -J T_prepass1 slurm/run.sbatch prepass.py --model $MODEL --rollouts data/r0.jsonl --out data/prepass_r0.pt
#   check the log: |mean log(pi_old/mu)| should be small (<~0.1). If it's large, STOP: prompt/template/sampler mismatch.

# then the three runs, submitted together (each is its own 1-GPU job)
sbatch -J T_dpo_r1   slurm/run.sbatch train_dpo.py --model $MODEL --pairs_from_rollouts data/r0.jsonl --out runs/dpo_r1
sbatch -J T_b2_r1    slurm/run.sbatch train_pg.py  --model $MODEL --rollouts data/r0.jsonl --prepass data/prepass_r0.pt --out runs/b2_r1
sbatch -J T_naive_r1 slurm/run.sbatch train_pg.py  --model $MODEL --rollouts data/r0.jsonl --prepass data/prepass_r0.pt --out runs/naive_r1 --naive
```
Add `--qlora` to all three to follow the "QLoRA" wording (note: π_old is computed in bf16, so with NF4
the ratio ρ starts slightly off 1 — mention it). To use `mine_pairs.py` output instead: `--pairs data/pairs_r0.jsonl`.

Hand `runs/*_r1/adapter/` to the CPU side (C5, round-1 sampling from the better of DPO/B2).

## 3. Round 2 (≈ 45 GPU-min) — after `data/r1.jsonl` arrives

`BEST` = the round-1 run whose GGUF sampled `r1.jsonl` (that is the new π_old).
```bash
sbatch -J T_prepass2 slurm/run.sbatch prepass.py --model $MODEL --rollouts data/r1.jsonl data/r0.jsonl \
       --adapter runs/$BEST/adapter --out data/prepass_r2.pt
sbatch -J T_b2_r2  slurm/run.sbatch train_pg.py --model $MODEL --rollouts data/r1.jsonl data/r0.jsonl \
       --prepass data/prepass_r2.pt --init_adapter runs/$BEST/adapter --out runs/b2_r2
sbatch -J T_dpo_r2 slurm/run.sbatch train_dpo.py --model $MODEL --pairs_from_rollouts data/r1.jsonl \
       --init_adapter runs/dpo_r1/adapter --ref init --out runs/dpo_r2     # or --ref base; justify
```
(B2-r2 continues from the policy that sampled r1, so π_old = that policy; the stale r0 rows are
reweighted by w = min(π_old_new / µ_r0, C).)

## 4. Analysis (CPU, any machine with the .pt files)

```bash
python analysis.py gap    --rollouts data/r0.jsonl --prepass data/prepass_r0.pt --out plots   # Q1
python analysis.py ess    --rollouts data/r0.jsonl --prepass data/prepass_r2.pt --out plots   # Q2
python analysis.py curves --runs runs/dpo_r1 runs/b2_r1 runs/naive_r1 --out plots
python analysis.py curves --runs runs/dpo_r2 runs/b2_r2 --out plots/r2
```
Each run's `metrics.jsonl` has a `data` line with zero-variance fraction, mean train reward, and how
many completions the loss actually used (Q3: DPO uses 2×pairs, B2 uses all non-zero-variance groups).
`lora_targets.txt` lists exactly which modules the adapter trained (Q4; important for MoE / SSM).

## Defaults (from the brief)
ε = 0.2, C = 2, β_KL = 0.02, 2 passes, G = 8, LoRA r = 16 / α = 32 on all linear layers, lr 2e-5,
DPO β = 0.1. Ablation ideas (one extra job): `--no_std_norm` (Dr. GRPO), `--trunc_c 10`, `--kl_beta 0`,
`--r 64`, `--targets q_proj,k_proj,v_proj,o_proj`.
