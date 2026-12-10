#!/bin/bash
M=~/models/llama32-1b-hf
cd ~/rl_cpu
cat r1_raw_0.jsonl r1_raw_1.jsonl r1_raw_2.jsonl > r1_all_raw.jsonl
cd ~/lab
python ~/rl_cpu/score_rollouts.py --env env/my_env.py --tasks data/tasks.jsonl --rollouts ~/rl_cpu/r1_all_raw.jsonl --out ~/rl_gpu/data/r1.jsonl
python tools/mine_pairs.py --env env/my_env.py --rollouts ~/rl_gpu/data/r1.jsonl --out ~/rl_gpu/data/pairs_r1.jsonl | head -3
cd ~/rl_gpu
./run_job.sh prepass2 prepass.py --model $M --rollouts data/r1.jsonl data/r0.jsonl --adapter runs/dpo_r1/adapter --out data/prepass_r2.pt || exit 1
./run_job.sh dpo_r2 train_dpo.py --model $M --pairs_from_rollouts data/r1.jsonl --init_adapter runs/dpo_r1/adapter --ref init --out runs/dpo_r2 --lr 3e-5
./run_job.sh b2_r2  train_pg.py  --model $M --rollouts data/r1.jsonl data/r0.jsonl --prepass data/prepass_r2.pt --init_adapter runs/dpo_r1/adapter --out runs/b2_r2 --lr 3e-5
echo ROUND2 DONE
./eval_models.sh dpo_r2 b2_r2
echo EVAL2 DONE
