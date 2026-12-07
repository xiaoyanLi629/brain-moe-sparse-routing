#!/usr/bin/env python3
"""
=============================================================================
Stage 9 (revision): Layer-resolved routing concentration
=============================================================================

Reviewer 1: "Expert specialization is assessed at an aggregate level, which may
obscure layer-specific, context-dependent, or sequence-level specialization
effects within MoE models."

The reviewer is right, and the answer is more interesting than either of us
expected. Pooling expert activations over all MoE layers makes routing look more
uniform than any single layer actually is, because different layers concentrate
on different experts and the concentrations cancel.

For Switch-8, aggregate Gini is 0.122, but the encoder MoE layers run from
Gini = 0.161 at layer 1 to 0.446 at layer 11 -- a monotone increase with depth.
Every individual layer is more concentrated than the pooled distribution.

A CAVEAT WE MUST NOT WALK INTO
------------------------------
Switch is a seq2seq model and has MoE layers in the decoder as well. In this
analysis the decoder is fed a single start token per sequence
(decoder_input_ids = input_ids[:, :1]) because there is no generation task -- we
run one forward pass purely to read the router. Its MoE layers therefore see
318 activations in total, against 27,040 per encoder layer, and unsurprisingly
push those few tokens to one expert (layer 19: 100% of activations on expert 7).

That is not specialization. It is a single token going somewhere. Reporting it as
layer-specific specialization would be indefensible, so decoder layers are
excluded here and the exclusion is stated in the paper.

Decoder-only models (Qwen, DeepSeek) have no such problem: every MoE layer sees
the full input sequence.

Output: results/run_<ts>/moe_analysis/layerwise_routing.json
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from configs import config

# A layer whose total activation count is below this is not interpretable.
# It flags the Switch decoder layers (318 activations, i.e. one token per
# sequence) without hard-coding anything about the architecture.
MIN_ACTIVATIONS = 5000


def gini(x):
    x = np.abs(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(x) / (n * x.sum()))


def effective_experts(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    config.initialize_run_directories()
    moe = config.RESULTS_DIR / "moe_analysis"

    print("=" * 70)
    print("  Stage 9: layer-resolved routing concentration")
    print("=" * 70)

    out = {}

    for f in sorted(moe.glob("moe_analysis_*.json")):
        d = json.loads(f.read_text())
        name = d["model"]["short_name"]
        n_exp = int(d["n_experts"])
        pcl = d.get("per_category_layer_expert_counts") or {}
        if not pcl:
            print(f"\n  {name}: no layer-wise data, skipping")
            continue

        cats = sorted(pcl)
        layer_ids = sorted({int(l) for c in cats for l in pcl[c]})

        # The stored key is the hook-registration index, and the filter matched
        # more modules than actually route (DeepSeek registers 64 expert
        # gate_proj modules per block, so its router indices land at 65, 131,
        # 197, ... -- 27 routers spread over 1782 slots). named_modules() walks
        # the graph in definition order, so the k-th router IS the k-th MoE
        # layer: rank restores true depth.
        depth_of = {L: i for i, L in enumerate(layer_ids)}

        rows, excluded = [], []
        for L in layer_ids:
            pooled = np.zeros(n_exp)
            M = np.zeros((n_exp, len(cats)))
            for ci, c in enumerate(cats):
                for e, cnt in pcl[c].get(str(L), {}).items():
                    pooled[int(e)] += cnt
                    M[int(e), ci] += cnt
            total = pooled.sum()
            if total == 0:
                continue
            if total < MIN_ACTIVATIONS:
                excluded.append({"depth": depth_of[L], "hook_index": L,
                                 "activations": int(total)})
                continue

            freq = pooled / total
            rowsum = M.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                P = np.where(rowsum > 0, M / rowsum, 0.0)
            used = rowsum.ravel() > 0
            sel = float(P.max(axis=1)[used].mean()) if used.any() else float("nan")

            rows.append({
                "depth": depth_of[L],
                "hook_index": L,
                "activations": int(total),
                "gini": round(gini(freq), 4),
                "effective_experts": round(effective_experts(freq), 2),
                "effective_fraction": round(effective_experts(freq) / n_exp, 3),
                "dominant_over_uniform": round(float(freq.max()) * n_exp, 2),
                "category_selectivity": round(sel, 4),
                "selectivity_over_uniform": round(sel * len(cats), 2),
            })

        if not rows:
            print(f"\n  {name}: every layer below the activation floor, skipping")
            continue

        g = np.array([r["gini"] for r in rows])
        agg = float(d["sparsity_metrics"]["gini"])

        print(f"\n  ── {name}  ({len(rows)} interpretable MoE layers, {n_exp} experts)")
        print(f"     aggregate Gini (pooled over layers): {agg:.4f}")
        print(f"     layer  activations   Gini   E_eff   sel/uniform")
        for r in rows:
            print(f"      {r['depth']:>3}   {r['activations']:>9}  "
                  f"{r['gini']:.3f}  {r['effective_fraction']*100:>3.0f}%   "
                  f"{r['selectivity_over_uniform']:.2f}x")
        if excluded:
            tot = ", ".join(f"L{e['depth']}({e['activations']})" for e in excluded)
            print(f"     excluded (<{MIN_ACTIVATIONS} activations): {tot}")

        print(f"     -> per-layer Gini {g.min():.3f}-{g.max():.3f}, "
              f"mean {g.mean():.3f}; aggregate {agg:.3f}")
        if g.min() > agg:
            print(f"     -> EVERY layer is more concentrated than the pooled "
                  f"distribution: layer-specific concentrations cancel out.")

        # monotone trend with depth?
        if len(g) >= 3:
            r_spear = float(np.corrcoef(np.arange(len(g)), g)[0, 1])
            print(f"     -> Gini vs depth: r = {r_spear:+.3f}")
        else:
            r_spear = None

        out[name] = {
            "n_experts": n_exp,
            "aggregate_gini": round(agg, 4),
            "per_layer": rows,
            "excluded_layers": excluded,
            "min_activations_threshold": MIN_ACTIVATIONS,
            "summary": {
                "n_interpretable_layers": len(rows),
                "gini_min": round(float(g.min()), 4),
                "gini_max": round(float(g.max()), 4),
                "gini_mean": round(float(g.mean()), 4),
                "every_layer_above_aggregate": bool(g.min() > agg),
                "gini_depth_correlation": (round(r_spear, 3)
                                           if r_spear is not None else None),
            },
        }

    payload = {
        "description": (
            "Layer-resolved routing concentration, in response to Reviewer 1. "
            "Pooling expert activations over MoE layers understates the "
            "concentration present in any single layer, because different layers "
            "concentrate on different experts and cancel."
        ),
        "decoder_caveat": (
            "For seq2seq models (Switch) the decoder MoE layers are excluded. We "
            "run a single forward pass to read the router and there is no "
            "generation task, so the decoder receives one start token per "
            "sequence. Its layers therefore see ~2% of the activations of an "
            "encoder layer and trivially send them to a single expert. That is "
            "not specialization, and reporting it as such would be wrong."
        ),
        "models": out,
    }
    (moe / "layerwise_routing.json").write_text(json.dumps(payload, indent=2))
    print(f"\n  -> {moe / 'layerwise_routing.json'}")


if __name__ == "__main__":
    main()
