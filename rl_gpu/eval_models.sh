#!/bin/bash
set -e
M=~/models/llama32-1b-hf; LC=~/llama.cpp; S=~/rl_cpu/build/sampler
mkdir -p eval
for R in "$@"; do
  if [ ! -f runs/$R/q4.gguf ]; then
    python merge.py --model $M --adapter runs/$R/adapter --out runs/$R/merged
    python $LC/convert_hf_to_gguf.py runs/$R/merged --outtype f16 --outfile runs/$R/f16.gguf
    $LC/build/bin/llama-quantize runs/$R/f16.gguf runs/$R/q4.gguf Q4_K_M > /dev/null 2>&1
    rm -f runs/$R/f16.gguf
  fi
  echo ">>> $R: GGUF ready"
  nohup $S --mode shared --model runs/$R/q4.gguf --tasks ~/rl_cpu/heldout_tok.jsonl --G 16 --out eval/${R}_raw.jsonl --threads 16 --round 99 --seed 777 > eval/${R}_log.txt 2>&1 &
done
wait
cd ~/lab
for R in "$@"; do
  python ~/rl_cpu/score_rollouts.py --env env/my_env.py --tasks data/tasks.jsonl --rollouts ~/rl_gpu/eval/${R}_raw.jsonl --out ~/rl_gpu/eval/eval_${R}.jsonl > /dev/null
done
cd ~/rl_gpu
python ~/rl_cpu/eval_passk.py --rollouts ~/rl_cpu/eval_base.jsonl $(for R in "$@"; do echo eval/eval_${R}.jsonl; done) --out eval/passk.md
