#!/usr/bin/env python3
"""
=============================================================================
Stage 8 (revision): Group-level routing characterisation + Top-k gradient
=============================================================================

Written for the TST major revision. It replaces the efficiency-group contrast
that all three reviewers flagged as circular:

    The submitted manuscript split participants into high/low efficiency by a
    median split on Working-Memory activation sparsity, then tested whether the
    groups differed in sparsity. That is a tautology, not a finding -- a median
    split on X will always separate X with a large effect size. Reviewer 2 put
    it plainly: "Wasn't that how grouping was done? Is that an unexpected
    outcome?"

This script therefore characterises biological routing at the GROUP level over
all N=100 participants, with no efficiency split at all, and reports bootstrap
confidence intervals (Reviewer 3). The brain is the reference point for the
cross-domain comparison; it is not itself split into groups.

It also formalises the Top-k routing gradient that Reviewer 2 pointed out:
Switch (Top-1) -> Qwen (Top-4) -> DeepSeek (Top-6) is a natural sparsity
gradient across architectures, and it answers the ablation request without
retraining anything.

Outputs: results/run_<ts>/neuroscience/group_level_routing.json
         results/run_<ts>/moe_analysis/topk_gradient.json
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from configs import config

RNG_SEED = 20260712          # Reviewer 3 asked for seeds to be reported
N_BOOTSTRAP = 10000


def gini(x):
    """Gini coefficient of a non-negative activation vector."""
    x = np.abs(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(x) / (n * x.sum()))


def boot_ci(values, stat=np.mean, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """Percentile bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    boots = np.array([stat(rng.choice(values, values.size, replace=True))
                      for _ in range(n_boot)])
    return float(stat(values)), [float(np.percentile(boots, 2.5)),
                                 float(np.percentile(boots, 97.5))]


def main():
    # Resolves results/run_<PROJECT2_RUN_TIMESTAMP>/ (module-level RESULTS_DIR is
    # just results/ until the run directories are initialised).
    config.initialize_run_directories()
    run = config.RESULTS_DIR
    neuro = run / "neuroscience"
    moe = run / "moe_analysis"

    print("=" * 62)
    print("  Stage 8 (revision): group-level characterisation")
    print(f"  Run: {run.name}   seed: {RNG_SEED}   bootstrap: {N_BOOTSTRAP}")
    print("=" * 62)

    # ---------------------------------------------------------------- brain
    with open(neuro / "activation_matrix.pkl", "rb") as f:
        am = pickle.load(f)
    data = np.asarray(am["data"])           # (n_subjects, n_tasks, n_parcels)
    tasks = list(am["tasks"])
    n_sub, n_task, n_parcel = data.shape
    print(f"\nBrain: {n_sub} subjects x {n_task} tasks x {n_parcel} parcels")

    # Gini per (subject, task) -- no efficiency split anywhere
    g = np.zeros((n_sub, n_task))
    for s in range(n_sub):
        for t in range(n_task):
            g[s, t] = gini(data[s, t])

    per_subject = g.mean(axis=1)            # each subject's mean Gini
    overall_mean, overall_ci = boot_ci(per_subject)

    per_task = {}
    for t, name in enumerate(tasks):
        m, ci = boot_ci(g[:, t])
        per_task[name] = {"mean_gini": round(m, 4),
                          "ci95": [round(ci[0], 4), round(ci[1], 4)],
                          "sd": round(float(g[:, t].std(ddof=1)), 4)}
        print(f"  {name:12} Gini = {m:.3f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")

    print(f"\n  OVERALL      Gini = {overall_mean:.3f} "
          f" 95% CI [{overall_ci[0]:.3f}, {overall_ci[1]:.3f}]")

    brain = {
        "n_subjects": n_sub,
        "n_tasks": n_task,
        "n_parcels": n_parcel,
        "efficiency_split": None,
        "note": ("Group-level characterisation over all participants. No "
                 "high/low efficiency split is performed: the submitted "
                 "version defined the groups by the same sparsity metric it "
                 "then tested, which is circular (Reviewers 1-3). The "
                 "individual-differences question is addressed separately in "
                 "the companion paper, which finds no candidate routing "
                 "property survives FDR correction."),
        "aggregate_sparsity_gini": {
            "mean": round(overall_mean, 4),
            "ci95": [round(overall_ci[0], 4), round(overall_ci[1], 4)],
            "sd_across_subjects": round(float(per_subject.std(ddof=1)), 4),
        },
        "per_task": per_task,
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "seed": RNG_SEED,
                      "method": "percentile"},
    }
    (neuro / "group_level_routing.json").write_text(json.dumps(brain, indent=2))
    print(f"\n  -> {neuro / 'group_level_routing.json'}")

    # ------------------------------------------------------------ Top-k MoE
    print("\n" + "-" * 62)
    print("  Top-k routing gradient (Reviewer 2)")
    print("-" * 62)

    rows = []
    for f in sorted(moe.glob("moe_analysis_*.json")):
        if "backup" in str(f):
            continue
        d = json.loads(f.read_text())
        n_exp = int(d["n_experts"])
        top_k = int(d["top_k"])
        freqs = np.array([float(v) for v in d["expert_frequency"].values()])
        dominant = float(freqs.max())
        uniform = 1.0 / n_exp
        sm = d.get("sparsity_metrics", {})
        rows.append({
            "model": d["model"]["short_name"],
            "n_experts": n_exp,
            "top_k": top_k,
            "dominant_expert_share": round(dominant, 4),
            "uniform_baseline": round(uniform, 4),
            "dominant_over_uniform": round(dominant / uniform, 2),
            "gini": round(float(sm.get("gini", float("nan"))), 4),
            "effective_experts": round(float(sm.get("effective_experts", float("nan"))), 1),
            "effective_fraction": round(float(sm.get("effective_experts", 0)) / n_exp, 3),
            "total_tokens": d.get("total_tokens_processed"),
        })

    rows.sort(key=lambda r: r["top_k"])
    for r in rows:
        print(f"  {r['model']:14} Top-{r['top_k']}  "
              f"dominant={r['dominant_expert_share']:.4f}  "
              f"(uniform={r['uniform_baseline']:.4f}, "
              f"ratio={r['dominant_over_uniform']:.2f}x)  "
              f"Gini={r['gini']:.3f}  E_eff={r['effective_fraction']*100:.0f}%")

    dom = [r["dominant_expert_share"] for r in rows]
    ratio = [r["dominant_over_uniform"] for r in rows]
    gini_v = [r["gini"] for r in rows]

    raw_monotone = bool(np.all(np.diff(dom) < 0))
    ratio_monotone = bool(np.all(np.diff(ratio) < 0)) or bool(np.all(np.diff(ratio) > 0))
    gini_monotone = bool(np.all(np.diff(gini_v) < 0)) or bool(np.all(np.diff(gini_v) > 0))

    print()
    print(f"  raw dominant share decreases monotonically with Top-k : {raw_monotone}")
    print(f"  ratio-to-uniform is monotone in Top-k                 : {ratio_monotone}")
    print(f"  Gini is monotone in Top-k                             : {gini_monotone}")
    print(f"  ratio-to-uniform range: {min(ratio):.2f}x - {max(ratio):.2f}x")

    out = {
        "description": (
            "Routing concentration across the three architectures, ordered by "
            "Top-k. Reviewer 2 observed that Top-1 gives the highest activation "
            "ratio for the most dominant expert, with Top-4 and Top-6 following "
            "in order, and read this as a routing-induced sparsity gradient."
        ),
        "models": rows,
        "findings": {
            "raw_dominant_share_monotone_in_topk": raw_monotone,
            "ratio_to_uniform_monotone_in_topk": ratio_monotone,
            "gini_monotone_in_topk": gini_monotone,
            "ratio_to_uniform_range": [float(min(ratio)), float(max(ratio))],
        },
        "interpretation": (
            "The reviewer's ordering is reproduced in the raw numbers: the "
            "dominant expert takes 32.9% of activations under Top-1, 5.5% under "
            "Top-4 and 4.9% under Top-6. But Top-k is confounded with expert "
            "count across these architectures (8, 60 and 64 experts "
            "respectively), and the raw share falls largely because there are "
            "more experts to spread over. Normalised against the uniform "
            "baseline 1/E, the gradient disappears: all three models "
            "concentrate on their dominant expert only about 2.6-3.3x above "
            "chance, and neither the ratio nor the Gini is monotone in Top-k. "
            "The three architectures are therefore far more alike than the raw "
            "numbers suggest, and none approaches the concentration seen in "
            "cortex. We report this as a corrective to the intuition that "
            "smaller Top-k straightforwardly buys sparser routing."
        ),
        "caveat": (
            "Top-k, expert count and model scale co-vary across these three "
            "public checkpoints, so this is a cross-architecture comparison, "
            "not a controlled ablation. A true load-balancing ablation would "
            "require retraining, which is outside the scope of this study."
        ),
    }
    (moe / "topk_gradient.json").write_text(json.dumps(out, indent=2))
    print(f"\n  -> {moe / 'topk_gradient.json'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
