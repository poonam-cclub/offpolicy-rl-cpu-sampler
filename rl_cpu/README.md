# CPU side: rollout sampler (Part A), scoring, C1

## Build (Mac, ~3 min)
```bash
cd rl_cpu
cmake -B build -DLLAMA_DIR=$HOME/llama.cpp     # the SAME llama.cpp you used to make the GGUF
cmake --build build -j
./build/sampler --help
```

## Make the task file (from your Lec27 lab/ folder)
```bash
python3 -m pip install transformers
cd ~/lab
python3 ~/rl_cpu/render_tasks.py --env env/my_env.py --tasks data/tasks.jsonl --split train \
    --hf ~/models/llama32-1b-hf --out ~/rl_cpu/train_tok.jsonl --limit 100
python3 ~/rl_cpu/render_tasks.py --env env/my_env.py --tasks data/tasks.jsonl --split heldout \
    --hf ~/models/llama32-1b-hf --out ~/rl_cpu/heldout_tok.jsonl
```

## Sample, then check C1
```bash
M=~/models/llama32-1b-Q4_K_M.gguf
T=4     # performance cores only (M1/M2 Air: 4)
# smoke test: 2 tasks
./build/sampler --mode shared --model $M --tasks train_tok.jsonl --out smoke.jsonl --limit 2 --threads $T
# C1
./build/sampler --mode rescore --model $M --rollouts smoke.jsonl --n 16 --threads $T --summary c1.json
```
The first line of the sampler's output says whether the GGUF tokenizer `MATCHES` the HF token ids.
That's also your "chat template is the same in both" check.

## Round 0 (background, ~1 h)
```bash
./build/sampler --mode shared --model $M --tasks train_tok.jsonl --out r0_raw.jsonl \
    --threads $T --round 0 --summary a1_summary.json
cd ~/lab && python3 ~/rl_cpu/score_rollouts.py --env env/my_env.py --tasks data/tasks.jsonl \
    --rollouts ~/rl_cpu/r0_raw.jsonl --out ~/rl_cpu/r0.jsonl
```
To go faster, split across the Mac and orca's CPU: `--shard 0 --nshards 2` on one machine and
`--shard 1 --nshards 2` on the other, then pass both files to `score_rollouts.py`.

## Part A timing: naive vs A1 (10 tasks each)
```bash
./build/sampler --mode naive  --model $M --tasks train_tok.jsonl --out /tmp/n.jsonl --limit 10 --threads $T --summary naive_summary.json
./build/sampler --mode shared --model $M --tasks train_tok.jsonl --out /tmp/s.jsonl --limit 10 --threads $T --summary a1_10_summary.json
```
Compare rollouts_per_hour, prefill_tokens_per_task, decode_tok_per_s and peak_rss_mb.

## Notes
- mu: T = 1 on the raw logits, full vocabulary, our own RNG. llama.cpp's sampler chain is not used,
  so its defaults (top-k 40, top-p 0.95, min-p 0.05, T 0.8) can't sneak in.
- Weight repacking is off, so a token's logits don't depend on its batch slot (found in Project 0).
  Flash attention is off by default for the same reason. `--flash-attn` turns it on.
- `rewards` is empty until `score_rollouts.py` fills it.
