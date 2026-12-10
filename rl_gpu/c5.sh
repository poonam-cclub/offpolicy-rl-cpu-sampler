#!/bin/bash
R=$1; S=~/rl_cpu/build/sampler
mkdir -p eval
$S --mode shared --greedy --G 1 --model runs/$R/q4.gguf --tasks ~/rl_cpu/heldout_tok.jsonl --limit 20 --max-new 128 --out eval/c5_${R}_greedy.jsonl --threads 16 2>/dev/null
$S --mode rescore --model runs/$R/q4.gguf --rollouts data/r0.jsonl --n 20 --threads 16 --summary eval/c5_${R}_ggufppl.json > /dev/null 2>&1
python c5_check.py --hf runs/$R/merged --greedy eval/c5_${R}_greedy.jsonl --ppl_rows data/r0.jsonl --gguf_ppl eval/c5_${R}_ggufppl.json --out eval/c5_${R}.json
