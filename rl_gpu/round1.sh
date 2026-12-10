#!/bin/bash
M=~/models/llama32-1b-hf
./run_job.sh prepass1 prepass.py --model $M --rollouts data/r0.jsonl --out data/prepass_r0.pt || exit 1
./run_job.sh b2_r1    train_pg.py  --model $M --rollouts data/r0.jsonl --prepass data/prepass_r0.pt --out runs/b2_r1 --lr 3e-5
./run_job.sh naive_r1 train_pg.py  --model $M --rollouts data/r0.jsonl --prepass data/prepass_r0.pt --out runs/naive_r1 --naive --lr 3e-5
./run_job.sh dpo_r1   train_dpo.py --model $M --pairs_from_rollouts data/r0.jsonl --out runs/dpo_r1 --lr 3e-5
echo ROUND1 DONE
