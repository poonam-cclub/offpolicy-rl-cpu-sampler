"""Build the policy through the Bhaskera framework (config -> build_model -> apply_lora).
Bhaskera's own loop computes cross-entropy only, so the DPO / B2 losses (losses.py) run on top
of the model Bhaskera builds. Liger and the fused linear-CE head are off: the RL losses need logits."""
import os

import torch
import yaml


def _cfg(model_id, out_dir, lora, r=16, alpha=32, dropout=0.05, targets="auto"):
    from bhaskera.config import load_config
    tm = ["auto"] if targets in ("auto", "all-linear") else [t.strip() for t in targets.split(",")]
    d = {
        "model": {"name": model_id, "dtype": "bfloat16", "attn_impl": "sdpa",
                  "use_liger_kernel": False, "fused_linear_ce": False, "quantization": "none"},
        "lora": {"enabled": bool(lora), "r": r, "alpha": alpha, "dropout": dropout, "target_modules": tm},
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "bhaskera.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(d, f)
    return load_config(path)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_policy(model_id, out_dir, r=16, alpha=32, dropout=0.05, targets="auto", init_adapter=None):
    from bhaskera.models.loader import build_model
    from bhaskera.models.lora import apply_lora
    dev = _device()
    cfg = _cfg(model_id, out_dir, lora=init_adapter is None, r=r, alpha=alpha, dropout=dropout, targets=targets)
    model, profile = build_model(cfg, dev)
    if init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    elif not hasattr(model, "peft_config"):
        model = apply_lora(model, cfg, profile)
    model.to(dev)
    model.print_trainable_parameters()
    return model


def build_frozen(model_id, out_dir, adapter=None):
    from bhaskera.models.loader import build_model
    dev = _device()
    cfg = _cfg(model_id, out_dir, lora=False)
    model, _ = build_model(cfg, dev)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(dev).eval()
    return model
