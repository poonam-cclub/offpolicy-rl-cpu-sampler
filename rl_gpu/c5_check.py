"""C5: GGUF (merged -> convert_hf_to_gguf -> Q4_K_M) vs HF merged: greedy agreement + perplexity (CPU)."""
import argparse, json, math
import torch
from transformers import AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True); ap.add_argument("--greedy", required=True)
ap.add_argument("--ppl_rows", required=True); ap.add_argument("--gguf_ppl", required=True)
ap.add_argument("--n_ppl", type=int, default=20); ap.add_argument("--out", default="c5.json")
ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args()
torch.set_num_threads(a.threads)
model = AutoModelForCausalLM.from_pretrained(a.hf, dtype=torch.float32).eval()
rows = [json.loads(l) for l in open(a.greedy) if l.strip()]
exact, pref, per = 0, [], []
for r in rows:
    p, g = r["prompt_token_ids"], r["token_ids"][0]
    with torch.no_grad():
        out = model.generate(torch.tensor([p]), max_new_tokens=len(g), do_sample=False, pad_token_id=model.config.eos_token_id)
    h = out[0, len(p):].tolist()
    n = 0
    while n < min(len(h), len(g)) and h[n] == g[n]: n += 1
    exact += h == g; pref.append(n / max(len(g), 1))
    per.append({"task_id": r["task_id"], "gguf_len": len(g), "hf_len": len(h), "shared_prefix": n, "exact": h == g})
    print(f"{r['task_id']}: exact={h == g} shared_prefix={n}/{len(g)}", flush=True)
tot_lp, tot_n, k = 0.0, 0, 0
for line in open(a.ppl_rows):
    r = json.loads(line); p = r["prompt_token_ids"]
    for comp in r["token_ids"]:
        if k >= a.n_ppl or not comp: continue
        ids = torch.tensor([p + comp])
        with torch.no_grad():
            lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
        lps = lp.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)[len(p) - 1:]
        tot_lp += lps.sum().item(); tot_n += len(comp); k += 1
    if k >= a.n_ppl: break
g = json.load(open(a.gguf_ppl))
res = {"check": "C5", "greedy_prompts": len(rows), "greedy_exact_agreement": exact / max(len(rows), 1),
       "greedy_mean_shared_prefix_frac": sum(pref) / max(len(pref), 1),
       "ppl_hf_merged": math.exp(-tot_lp / max(tot_n, 1)), "ppl_gguf_q4": g.get("ppl"), "ppl_tokens": tot_n,
       "path": "merge_and_unload -> convert_hf_to_gguf -> llama-quantize Q4_K_M", "per_prompt": per}
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_prompt"}, indent=2))
