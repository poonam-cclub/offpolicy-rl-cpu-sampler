#!/bin/bash
M=~/models/llama32-1b-hf
./run_job.sh b2_r2 train_pg.py --model $M --rollouts data/r1.jsonl data/r0.jsonl --prepass data/prepass_r2.pt --init_adapter runs/dpo_r1/adapter --out runs/b2_r2 --lr 3e-5 --kl_beta 0
./eval_models.sh dpo_r2 b2_r2
echo EVAL2 DONE
