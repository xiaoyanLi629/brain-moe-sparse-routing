"""Per-sample routing extraction for the split-half reliability analysis.

Re-runs the same forward passes as s05b (same samples, same order, same hook
classification logic), but one sample at a time, recording each sample's
layer -> expert count dict. This is what a split-half analysis needs and what
the aggregated JSONs cannot provide.

Like s05b, it passes one text per forward pass; s15 compares the two
runs as a check.

Output, one pickle per model:
  results/run_20260419_182908/moe_analysis/persample/persample_<model>.pkl
  {"model": short_name, "n_experts": E, "top_k": k,
   "data": {category: [ {layer: {expert: count}}, ... per sample ]}}

Usage:
  python s13_persample_routing.py                 # all six models
  python s13_persample_routing.py phi_moe         # just one
"""
import os
import sys
import gc
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s05b_multi_moe_analysis as s05b

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = os.environ.get("RUN_DIR", "run_20260419_182908")
OUT = ROOT / "results" / RUN_DIR / "moe_analysis" / "persample"
OUT.mkdir(parents=True, exist_ok=True)


def key_of(cfg):
    return cfg["short_name"].replace("-", "_").lower().replace(".", "")


def extract_per_sample(model, tokenizer, cfg, samples):
    n_experts, top_k, mtype = cfg["n_experts"], cfg["top_k"], cfg["model_type"]
    router_outputs = []

    def classify(t):
        # Same accept rule as s05b.extract_routing_patterns._classify_router_tensor
        if not isinstance(t, torch.Tensor) or t.dim() < 2 or t.numel() == 0:
            return None
        if t.dtype.is_floating_point:
            return "dist" if t.shape[-1] == n_experts else None
        if t.shape[-1] == top_k and 0 <= int(t.min()) and int(t.max()) < n_experts:
            return "idx"
        return None

    def make_hook(li):
        def hook(module, inp, out):
            outs = out if isinstance(out, tuple) else (out,)
            for o in outs:
                k = classify(o)
                if k:
                    router_outputs.append((li, k, o.detach().cpu()))
        return hook

    hooks = []
    for name, module in model.named_modules():
        nl = name.lower()
        if any(kw in nl for kw in ["router", "gate", "expert_gate"]):
            hooks.append(module.register_forward_hook(make_hook(len(hooks))))
    print(f"  {len(hooks)} routing layers hooked", flush=True)

    device = next(model.parameters()).device
    data = {}
    cats = [c["name"] if isinstance(c, dict) else c for c in s05b.INPUT_CATEGORIES]
    for cat in cats:
        texts = samples.get(cat, [])[:50]  # same cap as s05b
        per_sample = []
        for text in texts:
            router_outputs.clear()
            inputs = tokenizer([text], return_tensors="pt", max_length=128,
                               truncation=True, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                if mtype == "switch":
                    model(**inputs,
                          decoder_input_ids=inputs["input_ids"][:, :1],
                          use_cache=False)
                else:
                    model(**inputs, use_cache=False)

            counts = defaultdict(lambda: defaultdict(int))
            layers_with_dist = {l for l, k, _ in router_outputs if k == "dist"}
            for li, kind, t in router_outputs:
                if kind == "idx" and li in layers_with_dist:
                    continue
                if kind == "dist":
                    probs = t.view(-1, n_experts).float().numpy()
                    for tp in probs:
                        for idx in np.argsort(tp)[-top_k:]:
                            counts[li][int(idx)] += 1
                else:
                    sel = t.view(-1, top_k).float().numpy()
                    for te in sel:
                        for e in te:
                            counts[li][int(e)] += 1
            per_sample.append({int(l): dict(v) for l, v in counts.items()})
        data[cat] = per_sample
        tot = sum(sum(s.get(l, {}).get(e, 0) for l in s for e in s[l])
                  for s in per_sample)
        print(f"  {cfg['short_name']:14s} {cat:14s} {len(per_sample):3d} samples, "
              f"{tot} routed selections", flush=True)

    for h in hooks:
        h.remove()
    return data


def load_4bit_with_offload(cfg):
    """4-bit load with explicit fp32 CPU offload for cards smaller than the
    original 96 GB run. Mirrors s05b.load_model_and_tokenizer's causal branch."""
    from transformers import (AutoTokenizer, AutoModelForCausalLM, AutoConfig,
                              BitsAndBytesConfig)
    cache_dir = s05b.PROJECT_DIR / "models" / "huggingface_cache"
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"], cache_dir=cache_dir,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _cfg = AutoConfig.from_pretrained(cfg["name"], cache_dir=cache_dir,
                                      trust_remote_code=True, local_files_only=True)
    _cfg.use_cache = False
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["gate", "router"],
        llm_int8_enable_fp32_cpu_offload=True,
    )
    extra = {}
    if cfg["model_type"] == "phi_moe":
        extra["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(
        cfg["name"], config=_cfg, local_files_only=True, cache_dir=cache_dir,
        device_map="auto", max_memory={0: "29GiB", "cpu": "400GiB"},
        quantization_config=quant, torch_dtype=torch.bfloat16,
        trust_remote_code=True, **extra)
    model.eval()
    return model, tokenizer


def main():
    want = sys.argv[1:]
    s05b.setup_hf_mirror()
    samples = s05b.load_samples_from_huggingface(n_samples_per_category=100)
    for cfg in s05b.MOE_MODELS:
        k = key_of(cfg)
        if want and k not in want:
            continue
        outp = OUT / f"persample_{k}.pkl"
        if outp.exists():
            print(f"skip {k} (already extracted)", flush=True)
            continue
        print(f"=== {k} ===", flush=True)
        model, tokenizer = s05b.load_model_and_tokenizer(cfg)
        if model is None and cfg.get("load_in_4bit"):
            # 32 GB card: accelerate may dispatch some modules to CPU, which
            # plain 4-bit loading refuses. Allow fp32 CPU offload explicitly.
            print(f"retrying {k} with CPU offload enabled", flush=True)
            model, tokenizer = load_4bit_with_offload(cfg)
        if model is None:
            print(f"FAILED to load {k}", flush=True)
            continue
        data = extract_per_sample(model, tokenizer, cfg, samples)
        with open(outp, "wb") as f:
            pickle.dump({"model": cfg["short_name"], "n_experts": cfg["n_experts"],
                         "top_k": cfg["top_k"], "data": data}, f)
        print(f"saved {outp}", flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
