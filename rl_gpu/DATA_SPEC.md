# Rollout file contract (CPU sampler → GPU trainer)

One JSON object per line, **one line per task**. Lec27 fields stay, so `calibrate.py`
and `mine_pairs.py` still work.

```json
{
  "task_id": "sql_017",
  "model": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
  "temperature": 1.0,
  "max_tokens": 384,
  "completions": ["SELECT ...", "..."],                 // G = 8 strings
  "prompt_token_ids": [128000, 128006, ...],           // EXACT tokens fed to llama.cpp, incl. BOS + chat template
  "token_ids": [[...], [...], ...],                    // G lists, completion tokens only (incl. EOS if sampled)
  "behavior_logprobs": [[...], [...], ...],            // same shape as token_ids
  "rewards": [1.0, 0.0, ...],                          // G floats from the verifier
  "sampler": {"model_file": "...", "quantization": "Q4_K_M", "round": 0, "seed": 1234,
              "settings": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                           "repeat_penalty": 1.0, "G": 8, "max_new": 384, "grammar": null}}
}
```

## Must hold, or every importance weight is wrong
1. `behavior_logprobs[i][t]` = `log_softmax(logits / 1.0)[token_ids[i][t]]`, computed from the
   raw logits, with **no** top-k / top-p / min-p / repetition penalty (llama.cpp defaults change all of these).
2. `prompt_token_ids` is what was actually decoded from. If you prune the schema (A2-b), store the
   **pruned** prompt's tokens. If you use a grammar (A2-a), store the **masked, renormalised** logprob
   and set `sampler.settings.grammar`.
3. The GGUF is converted from the **same HF checkpoint** the trainer loads, and the chat template is
   identical.
4. `len(token_ids[i]) == len(behavior_logprobs[i])` for every i.

## File names
Keep one file per round: `r0.jsonl`, `r1.jsonl`. The trainer uses the file name to keep stale
round-0 and fresh round-1 rows apart, so don't rename files after the prepass.

## Handover
- **CPU → GPU:** `r0.jsonl` (≈200 train tasks × 8), then `r1.jsonl`.
- **GPU → CPU:** `runs/<name>/adapter/` (PEFT adapter, unmerged) for `convert_lora_to_gguf.py`
  and `--lora`. If it doesn't convert: `python merge.py ...` → `convert_hf_to_gguf.py` → `llama-quantize Q4_K_M`.
