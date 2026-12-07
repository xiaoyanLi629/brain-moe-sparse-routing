"""Cheap (no-inference) robustness analyses for the revision.

1. Cortex split-half reliability of the signed task-similarity structure:
   split the 100 participants into random halves, build each half's 7x360
   group-mean signed profiles, correlate tasks within each half, and compare
   the two off-diagonal vectors (Pearson r and sign agreement). 1000 splits.

2. Matched-n Gini: subsample the 360 parcels down to n in {8, 16, 60, 64}
   (the expert counts of the six models) and recompute the cortical Gini,
   10000 subsamples per n. Answers "is the cortex-vs-MoE Gini comparison an
   artifact of unit count?"

3. Size-corrected expert selectivity: recompute each model's dominant-category
   share on the uniform-prior posterior P(c|e) ~ P(e|c), which removes the
   unequal-category-size effect analytically; its chance level is exactly 1/7.

Writes results/run_20260419_182908/comparison/reliability_analyses.json
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1] / "results" / os.environ.get("RUN_DIR", "run_20260419_182908")
rng = np.random.default_rng(20260818)

out = {}

# ---------------------------------------------------------------- 1. cortex split-half
am = pickle.load(open(RUN / "neuroscience/activation_matrix.pkl", "rb"))
A = np.asarray(am["data"])            # (100, 7, 360), signed betas
tasks = am["tasks"]
n_sub = A.shape[0]
iu = np.triu_indices(7, 1)

def offdiag_corr(half):               # half: (n, 7, 360)
    G = half.mean(axis=0)             # (7, 360) group-mean signed profiles
    C = np.corrcoef(G)
    return C[iu]

rs, signs = [], []
for _ in range(1000):
    perm = rng.permutation(n_sub)
    a, b = A[perm[:n_sub // 2]], A[perm[n_sub // 2:]]
    va, vb = offdiag_corr(a), offdiag_corr(b)
    rs.append(np.corrcoef(va, vb)[0, 1])
    signs.append(np.mean(np.sign(va) == np.sign(vb)))
full = offdiag_corr(A)
out["cortex_split_half"] = {
    "n_splits": 1000,
    "offdiag_r_between_halves_mean": float(np.mean(rs)),
    "offdiag_r_between_halves_ci": [float(np.percentile(rs, 2.5)),
                                    float(np.percentile(rs, 97.5))],
    "sign_agreement_mean": float(np.mean(signs)),
    "sign_agreement_ci": [float(np.percentile(signs, 2.5)),
                          float(np.percentile(signs, 97.5))],
    "full_sample_mean_offdiag": float(full.mean()),
}
print("cortex split-half: r(half A, half B) =", round(np.mean(rs), 3),
      "sign agreement =", round(float(np.mean(signs)), 3))

# ---------------------------------------------------------------- 2. matched-n Gini
def gini(x):
    x = np.sort(np.abs(x))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))

G = np.abs(A).mean(axis=0)            # (7, 360) group-mean |beta| per task
full_gini = np.mean([gini(G[t]) for t in range(7)])
matched = {}
for n in [8, 16, 60, 64]:
    vals = []
    for _ in range(10000):
        idx = rng.choice(360, size=n, replace=False)
        vals.append(np.mean([gini(G[t][idx]) for t in range(7)]))
    matched[n] = {"mean": float(np.mean(vals)),
                  "ci": [float(np.percentile(vals, 2.5)),
                         float(np.percentile(vals, 97.5))]}
    print(f"cortex Gini at n={n}: {np.mean(vals):.3f} "
          f"[{matched[n]['ci'][0]:.3f}, {matched[n]['ci'][1]:.3f}]")
out["matched_n_gini"] = {"full_360_taskmean": float(full_gini), "subsampled": matched}

# ------------------------------------------------- 3. size-corrected selectivity
CATS = ["scientific", "social", "emotional", "procedural",
        "narrative", "mathematical", "risk_decision"]
MODELS = ["switch_8", "mixtral_8x7b", "qwen_moe", "deepseek_16b", "olmoe_7b", "phi_moe"]
corrected = {}
for m in MODELS:
    d = json.load(open(RUN / "moe_analysis" / f"moe_analysis_{m}.json"))
    E = d["n_experts"]
    M = np.zeros((7, E))
    for i, c in enumerate(CATS):
        for layer, counts in d["per_category_layer_expert_counts"][c].items():
            for e, n in counts.items():
                M[i, int(e)] += n
    P_ec = M / np.maximum(M.sum(axis=1, keepdims=True), 1)   # P(e|c), rows sum to 1
    denom = np.maximum(P_ec.sum(axis=0, keepdims=True), 1e-12)
    post = P_ec / denom                                      # uniform-prior P(c|e)
    used = M.sum(axis=0) > 1
    sel = post[:, used].max(axis=0)
    corrected[m] = {"mean_corrected_selectivity": float(sel.mean()),
                    "x_uniform": float(sel.mean() * 7)}
    print(f"{m:14s} size-corrected selectivity = {sel.mean():.3f} "
          f"({sel.mean()*7:.2f}x of 1/7)")
out["size_corrected_selectivity"] = corrected

outp = RUN / "comparison" / "reliability_analyses.json"
outp.parent.mkdir(exist_ok=True)
json.dump(out, open(outp, "w"), indent=2)
print("saved", outp)
