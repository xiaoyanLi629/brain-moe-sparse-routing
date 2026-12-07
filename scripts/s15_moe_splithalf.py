"""Split-half reliability of each MoE model's category-similarity structure,
plus an equal-token-count check of expert selectivity.

Inputs: persample_<model>.pkl files written by s13_persample_routing.py.

For each model:
  A. Sanity: correlate the per-sample aggregate's category profiles with the
     main run's profiles -- should be ~1.
  B. Split-half: 1000 random half-splits of each category's samples; each half
     gives a 7xE row-normalized profile matrix; correlate the two 7x7
     category-similarity matrices' off-diagonals (Pearson r + sign agreement).
     Cortex's own figure, computed identically over participants, is r = 0.93.
  C. Equal-token selectivity: multinomially thin every category's pooled
     expert-count vector to the smallest category's token total (100 draws),
     recompute mean dominant-category share. Chance is exactly 1/7 here.

Writes results/.../comparison/moe_splithalf.json
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1] / "results" / os.environ.get("RUN_DIR", "run_20260419_182908")
PS = RUN / "moe_analysis" / "persample"
CATS = ["scientific", "social", "emotional", "procedural",
        "narrative", "mathematical", "risk_decision"]
NAME2KEY = {"Switch-8": "switch_8", "Mixtral-8x7B": "mixtral_8x7b",
            "Qwen-MoE": "qwen_moe", "DeepSeek-16B": "deepseek_16b",
            "OLMoE-7B": "olmoe_7b", "Phi-3.5-MoE": "phi_moe"}
rng = np.random.default_rng(20260818)
iu = np.triu_indices(7, 1)

out = {}
for pkl in sorted(PS.glob("persample_*.pkl")):
    d = pickle.load(open(pkl, "rb"))
    E = d["n_experts"]
    key = NAME2KEY[d["model"]]

    # per-sample pooled-over-layers expert count vectors, per category
    cat_vecs = {}
    for c in CATS:
        vecs = []
        for s in d["data"][c]:
            v = np.zeros(E)
            for layer, counts in s.items():
                for e, n in counts.items():
                    v[int(e)] += n
            vecs.append(v)
        cat_vecs[c] = np.array(vecs)          # (n_samples, E)

    # A. sanity vs published run
    pub = json.load(open(RUN / "moe_analysis" / f"moe_analysis_{key}.json"))
    drift = []
    for c in CATS:
        v_new = cat_vecs[c].sum(axis=0)
        v_pub = np.zeros(E)
        for layer, counts in pub["per_category_layer_expert_counts"][c].items():
            for e, n in counts.items():
                v_pub[int(e)] += n
        p_new = v_new / max(v_new.sum(), 1)
        p_pub = v_pub / max(v_pub.sum(), 1)
        drift.append(np.corrcoef(p_new, p_pub)[0, 1])
    sanity_r = float(np.mean(drift))

    # B. split-half of the category-similarity structure
    def sim_offdiag(halves):
        M = np.array([cat_vecs[c][halves[c]].sum(axis=0) for c in CATS])
        M = M / np.maximum(M.sum(axis=1, keepdims=True), 1e-12)
        return np.corrcoef(M)[iu]

    rs, signs = [], []
    for _ in range(1000):
        ha, hb = {}, {}
        for c in CATS:
            n = len(cat_vecs[c])
            perm = rng.permutation(n)
            ha[c], hb[c] = perm[: n // 2], perm[n // 2:]
        va, vb = sim_offdiag(ha), sim_offdiag(hb)
        rs.append(np.corrcoef(va, vb)[0, 1])
        signs.append(np.mean(np.sign(va) == np.sign(vb)))

    # C. equal-token selectivity
    totals = {c: cat_vecs[c].sum() for c in CATS}
    t_min = int(min(totals.values()))
    sels = []
    for _ in range(100):
        M = []
        for c in CATS:
            v = cat_vecs[c].sum(axis=0)
            p = v / v.sum()
            M.append(rng.multinomial(t_min, p))
        M = np.array(M, dtype=float)
        cs = M.sum(axis=0)
        used = cs > 1
        sels.append(float((M[:, used].max(axis=0) / cs[used]).mean()))

    out[key] = {
        "sanity_profile_r_vs_published": sanity_r,
        "splithalf_offdiag_r_mean": float(np.mean(rs)),
        "splithalf_offdiag_r_ci": [float(np.percentile(rs, 2.5)),
                                   float(np.percentile(rs, 97.5))],
        "splithalf_sign_agreement": float(np.mean(signs)),
        "equal_token_selectivity_mean": float(np.mean(sels)),
        "equal_token_selectivity_x_uniform": float(np.mean(sels) * 7),
        "min_category_tokens": t_min,
    }
    print(f"{key:14s} sanity_r={sanity_r:.4f}  splithalf_r={np.mean(rs):.3f} "
          f"[{out[key]['splithalf_offdiag_r_ci'][0]:.3f},"
          f"{out[key]['splithalf_offdiag_r_ci'][1]:.3f}] "
          f"signs={np.mean(signs):.3f}  eqtok_sel={np.mean(sels):.3f} "
          f"({np.mean(sels)*7:.2f}x)")

json.dump(out, open(RUN / "comparison" / "moe_splithalf.json", "w"), indent=2)
print("saved", RUN / "comparison" / "moe_splithalf.json")
