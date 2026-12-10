"""Merge an adapter into the bf16 base (for C5 comparison, or the fallback GGUF
path: merge -> convert_hf_to_gguf.py -> llama-quantize Q4_K_M).

  python merge.py --model M --adapter runs/b2_r1/adapter --out runs/b2_r1/merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
try:
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
except TypeError:
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
model.save_pretrained(a.out)
AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
print("merged model saved to", a.out)
