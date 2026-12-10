#!/bin/bash
# usage: ./run_job.sh <name> <script.py> [args...]   (1 GPU, 40-min cap, logs to gpu_budget.csv)
NAME=$1; shift
mkdir -p logs
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
START=$(date +%s)
timeout 40m python "$@" 2>&1 | tee logs/$NAME.log
STATUS=${PIPESTATUS[0]}
MIN=$(( ($(date +%s) - START + 59) / 60 ))
echo "$(date +%F),$NAME,$MIN,exit=$STATUS" >> gpu_budget.csv
echo ">>> $NAME finished: $MIN min, exit=$STATUS"
exit $STATUS
