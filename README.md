# Off-policy RL with a quantized CPU sampler

We improve **Llama-3.2-1B-Instruct** at campus text-to-SQL (Lec27) with off-policy reinforcement learning.
All rollouts are sampled on **CPU** with llama.cpp from our own **Q4_K_M** GGUF; training runs on **one GPU**
with two losses written from scratch: **DPO** and an **importance-weighted clipped policy gradient (B2)**,
plus the required **naive B2** ablation and a **Bhaskera SFT** run. The sampler (µ, 4-bit) and the trainer
(π, bf16) are different models, so every gradient step is off-policy.

## Results (held-out: 40 tasks × 16 samples, Q4_K_M GGUF on CPU)

| Model | pass@1 | pass@8 |
|---|---|---|
| Base | 0.123 | 0.273 |
| Bhaskera SFT, round 1 | 0.128 | 0.304 |
| Naive B2, round 1 | 0.150 | 0.314 |
| B2, round 1 | 0.159 | 0.375 |
| DPO, round 1 | 0.355 | 0.499 |
| DPO, round 2 | 0.263 | 0.467 |
| **B2, round 2** | **0.392** | **0.500** |

Other key numbers: A1 prefix sharing **4.1×** rollouts/hour (576 → 2,361) and **61×** less prefill;
mean |log(π_old/µ)| = 0.154, 1.3% of tokens truncated at C = 2; naive B2 clips 9.2% of tokens vs 3.2% for B2;
stale round-0 data has sequence-level ESS 0.46% (token-level 88%); total GPU time **32 minutes**
(`results/gpu_budget.csv`).

---

## Repository layout

```
rl_cpu/                 CPU side (llama.cpp)
  sampler.cpp           A1 sampler: shared prefix + llama_memory_seq_cp + batched decode of G,
                        exact T=1 sampling from raw logits (no llama.cpp sampler chain)
                        modes: shared | naive | rescore (C1) | replay (C1) | --greedy (C5)
  CMakeLists.txt        builds `sampler` against a llama.cpp checkout
  render_tasks.py       task -> exact prompt token ids (HF chat template, fixed date) + shared prefix length
  score_rollouts.py     fills rewards with the Lec27 verifier, prints calibration stats
  eval_passk.py         unbiased pass@1 / pass@8
  my_env.py             Lec27 reference verifier used as the environment (21/21 verifier tests)
rl_gpu/                 GPU side (PyTorch + PEFT + Bhaskera)
  losses.py             DPO (B1), off-policy clipped PG with truncated IS (B2), naive ablation, REINFORCE
  tests/test_checks.py  checks C2, C3, C4 (CPU, seconds)
  tests/c3_trl_compare.py  C3 vs TRL DPOTrainer on 8 fixture pairs
  bhaskera_backend.py   model + LoRA built through Bhaskera (build_model, apply_lora)
  prepass.py            teacher-forced log π_old and log π_ref per token
  train_pg.py           B2 and naive B2 (--naive)
  train_dpo.py          DPO (--ref base | init)
  make_sft_data.py, sft_config.yaml   Bhaskera rejection-sampling SFT (bhaskera-train / bhaskera-export)
  merge.py, c5_check.py, c5.sh        C5 round trip
  eval_models.sh        merge -> convert_hf_to_gguf -> Q4_K_M -> held-out sampling -> pass@k
  round1.sh, round2.sh, round2b.sh    the two training rounds
  run_job.sh            one GPU, 40-minute cap, appends a row to gpu_budget.csv
  analysis.py           Q1 histogram, Q2 ESS, training curves
results/                pass@k tables, per-run training metrics, C1/C5 JSON, Part A timing summaries,
                        gap_stats.json, ess.json, plots, gpu_budget.csv, rollout_hashes.txt
```

Large files (models, rollouts, adapters) are not in the repository; `results/rollout_hashes.txt` lists
SHA-256 hashes of every rollout and evaluation file we used.

---

## How to rerun everything

The scripts assume this layout in your home directory (create symlinks from the repo):

```bash
git clone https://github.com/poonam-cclub/offpolicy-rl-cpu-sampler.git
cd offpolicy-rl-cpu-sampler
ln -s "$PWD/rl_cpu" ~/rl_cpu
ln -s "$PWD/rl_gpu" ~/rl_gpu
# also needed in ~: lab/ (Lec27 lab kit), llama.cpp/, models/, Bhaskera/
```

### 0. Environment

```bash
conda create -n rl python=3.11 -y && conda activate rl
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your CUDA driver
pip install transformers peft accelerate matplotlib pytest huggingface_hub
# Bhaskera (without letting it replace torch)
git clone https://github.com/dcll-iiitd/Bhaskera.git ~/Bhaskera
cd ~/Bhaskera && pip install -e . --no-deps
python - <<'EOF'
import tomllib, subprocess, sys
deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
todo = [d for d in deps if not d.lower().startswith(("torch", "vllm", "flash"))]
subprocess.run([sys.executable, "-m", "pip", "install", *todo])
EOF
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
pip install --no-deps trl                                                        # only for C3
```

### 1. Model and GGUF (CPU)

```bash
hf download unsloth/Llama-3.2-1B-Instruct --local-dir ~/models/llama32-1b-hf   # ungated copy of Meta's weights
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp && git checkout 40bf3642b
cmake -B build -DGGML_CUDA=OFF -DGGML_METAL=OFF && cmake --build build -j
pip install -r requirements.txt
python convert_hf_to_gguf.py ~/models/llama32-1b-hf --outtype f16 --outfile ~/models/llama32-1b-f16.gguf
./build/bin/llama-quantize ~/models/llama32-1b-f16.gguf ~/models/llama32-1b-Q4_K_M.gguf Q4_K_M
```

### 2. Environment and sampler (CPU)

```bash
cp ~/rl_cpu/my_env.py ~/lab/env/my_env.py
cd ~/lab && python tools/test_verifier.py --env env/my_env.py          # expect 21/21
cd ~/rl_cpu && cmake -B build -DLLAMA_DIR=$HOME/llama.cpp && cmake --build build -j
cd ~/lab
python ~/rl_cpu/render_tasks.py --env env/my_env.py --tasks data/tasks.jsonl --split train   --hf ~/models/llama32-1b-hf --out ~/rl_cpu/train_tok.jsonl
python ~/rl_cpu/render_tasks.py --env env/my_env.py --tasks data/tasks.jsonl --split heldout --hf ~/models/llama32-1b-hf --out ~/rl_cpu/heldout_tok.jsonl
```

### 3. Correctness checks before any GPU job

```bash
cd ~/rl_gpu && python tests/test_checks.py                    # C2, C3 (log 2, closed form), C4
python tests/c3_trl_compare.py --model sshleifer/tiny-gpt2     # C3 vs TRL
cd ~/rl_cpu && M=~/models/llama32-1b-Q4_K_M.gguf
./build/sampler --mode shared --model $M --tasks train_tok.jsonl --out smoke.jsonl --limit 2
./build/sampler --mode replay --model $M --rollouts smoke.jsonl --n 16      # C1: max |diff| = 0
```

### 4. Part A timing (laptop, 4 performance cores, charger on)

```bash
cd ~/rl_cpu
./build/sampler --mode naive  --model $M --tasks train_tok.jsonl --out /tmp/n.jsonl --limit 10 --threads 4 --summary naive_summary.json
./build/sampler --mode shared --model $M --tasks train_tok.jsonl --out /tmp/s.jsonl --limit 10 --threads 4 --summary a1_10_summary.json
```

### 5. Round 0 rollouts, scoring, calibration (CPU)

```bash
cd ~/rl_cpu      # 3 shards in parallel; the seed is tied to each task id, so shards = one run
for k in 0 1 2; do ./build/sampler --mode shared --model $M --tasks train_tok.jsonl --out r0_raw_$k.jsonl \
   --threads 16 --round 0 --seed 1234 --shard $k --nshards 3 & done; wait
cat r0_raw_*.jsonl > r0_all_raw.jsonl && mkdir -p ~/rl_gpu/data
cd ~/lab
python ~/rl_cpu/score_rollouts.py --env env/my_env.py --tasks data/tasks.jsonl --rollouts ~/rl_cpu/r0_all_raw.jsonl --out ~/rl_gpu/data/r0.jsonl
python tools/calibrate.py  --env env/my_env.py --rollouts ~/rl_gpu/data/r0.jsonl
python tools/mine_pairs.py --env env/my_env.py --rollouts ~/rl_gpu/data/r0.jsonl --out ~/rl_gpu/data/pairs_r0.jsonl
```

### 6. Base-model evaluation (CPU)

```bash
cd ~/rl_cpu
./build/sampler --mode shared --model $M --tasks heldout_tok.jsonl --G 16 --out eval_base_raw.jsonl --threads 16 --round 99 --seed 777
cd ~/lab && python ~/rl_cpu/score_rollouts.py --env env/my_env.py --tasks data/tasks.jsonl --rollouts ~/rl_cpu/eval_base_raw.jsonl --out ~/rl_cpu/eval_base.jsonl
```

### 7. Round 1 (GPU) and its evaluation (CPU)

```bash
cd ~/rl_gpu
./round1.sh                       # prepass 1, then B2, naive B2, DPO (each via run_job.sh)
./eval_models.sh dpo_r1 b2_r1 naive_r1
./c5.sh b2_r1                     # C5: greedy agreement + perplexity, GGUF vs HF merged
# Bhaskera SFT on the verifier-correct round-0 answers
python make_sft_data.py --rollouts data/r0.jsonl --lab ~/lab --out data/sft_r0.jsonl
./run_job.sh sft_r1 $(which bhaskera-train) --config sft_config.yaml
bhaskera-export --config sft_config.yaml --latest --out runs/sft_r1/hf_final
python ~/llama.cpp/convert_hf_to_gguf.py runs/sft_r1/hf_final --outtype f16 --outfile runs/sft_r1/f16.gguf
~/llama.cpp/build/bin/llama-quantize runs/sft_r1/f16.gguf runs/sft_r1/q4.gguf Q4_K_M
./eval_models.sh sft_r1
```

### 8. Round 1 rollouts from the better model, then round 2

```bash
cd ~/rl_cpu      # DPO-r1 was better in round 1
for k in 0 1 2; do ./build/sampler --mode shared --model ~/rl_gpu/runs/dpo_r1/q4.gguf --tasks train_tok.jsonl \
   --out r1_raw_$k.jsonl --threads 16 --round 1 --seed 4321 --shard $k --nshards 3 & done; wait
cd ~/rl_gpu
./round2.sh      # scores r1, prepass 2 (r1 + stale r0 under DPO-r1), DPO-r2, B2-r2 with beta_KL = 0.02
                 # B2-r2 with beta_KL = 0.02 diverges on stale tokens (k3 KL explodes; see report, Q2)
./round2b.sh     # final B2-r2 with --kl_beta 0, then evaluates dpo_r2 and b2_r2
```

### 9. Final table and analysis

```bash
cd ~/rl_gpu
python ~/rl_cpu/eval_passk.py --rollouts ~/rl_cpu/eval_base.jsonl eval/eval_dpo_r1.jsonl eval/eval_b2_r1.jsonl \
   eval/eval_naive_r1.jsonl eval/eval_sft_r1.jsonl eval/eval_dpo_r2.jsonl eval/eval_b2_r2.jsonl --out eval/passk_final.md
python analysis.py gap    --rollouts data/r0.jsonl --prepass data/prepass_r0.pt --out plots   # Q1
python analysis.py ess    --rollouts data/r0.jsonl --prepass data/prepass_r2.pt --out plots   # Q2
python analysis.py curves --runs runs/dpo_r1 runs/b2_r1 runs/naive_r1 --out plots
```

Expected time: rollouts ≈ 10 min per round on a 96-core CPU (≈ 45–60 min on a laptop), each held-out
evaluation ≈ 10–15 min on CPU, all GPU jobs together ≈ 30 GPU-minutes on one A100-class GPU.

---

## Settings that define µ (all rollouts)
Temperature 1.0, top-k 0, top-p 1.0, min-p 0.0, no repetition penalty, G = 8 (16 for evaluation),
at most 384 new tokens. The sampler draws from the raw softmax itself; weight repacking and flash attention
are off. Each rollout row stores `prompt_token_ids`, `token_ids`, `behavior_logprobs`, `rewards` and the full
`sampler` configuration.

## Hyperparameters
LoRA r = 16, α = 32, dropout 0.05 on q/k/v/o and gate/up/down projections (11.3M trainable, 0.9%), bf16,
learning rate 3e-5, 2 passes. B2: ε = 0.2, C = 2, β_KL = 0.02 (0 in round 2). DPO: β = 0.1;
round-2 reference = the round-1 policy.

## Deviations from the brief
- GPU jobs ran on a lab GPU server (`orca`) under the same one-GPU, 40-minute rule, because the
  Param Rudra login failed.
- bf16 LoRA instead of QLoRA (a 1B model fits easily).
- C5 used the merge path (merge → convert_hf_to_gguf → Q4_K_M).
- A2 and our own Q5 ablation were not completed.

## Contributions
- **Rave Shekhar Tiwari (CPU / inference):** llama.cpp CPU build and Q4_K_M conversion, the A1 shared-prefix
  sampler (`rl_cpu/`), round-0 and round-1 rollouts, Part A timing measurements, check C1, the GGUF round
  trip and held-out evaluation.
- **Poonam Dubey (GPU / RL):** DPO and B2 losses and the naive ablation (`rl_gpu/losses.py`), checks C2–C5,
  the Bhaskera-based training scripts, prepasses and both training rounds, the GPU budget, analysis,
  report and slides.
