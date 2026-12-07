"""Figure 3 -- layer-resolved routing.  ->  fig4_layerwise.pdf

Reviewer 1 asked whether assessing expert specialization in aggregate obscures
layer-specific effects. It does, and this is the figure for that answer -- the
section had a table and no picture. The radar that used to hang off Figure 2 as a
lone fourth panel lives here now, where it belongs with the other per-model summaries.

The point the figure has to carry: concentration and specialization come apart.
Panels a and b show routing getting *more* concentrated with depth, past cortex in
DeepSeek's middle layers. Panel c shows category selectivity flat and low, 1.4-2.4x chance, at
every one of those depths. Concentrated, but not selective.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as F

F.apply()
for _a in ['TITLE', 'LABEL', 'TICK', 'LEGEND', 'CELL', 'PANEL', 'ANNOT']:
    if hasattr(F, _a):
        setattr(F, _a, getattr(F, _a) + 2)
F.apply()

RUN = ROOT / "results" / "run_20260419_182908"
OUT = ROOT / "papers" / "journal_TST_Tsinghua"

lw = json.loads((RUN / "moe_analysis" / "layerwise_routing.json").read_text())["models"]
group = json.loads((RUN / "neuroscience" / "group_level_routing.json").read_text())
BRAIN = group["aggregate_sparsity_gini"]["mean"]

ORDER = ['Switch-8', 'Mixtral-8x7B', 'Qwen-MoE', 'DeepSeek-16B', 'OLMoE-7B', 'Phi-3.5-MoE']
COLOR = {
    "Switch-8": "#4285F4",
    "Mixtral-8x7B": "#E74C3C",
    "Qwen-MoE": "#FF6A00",
    "DeepSeek-16B": "#00D4AA",
    "OLMoE-7B": "#8E44AD",
    "Phi-3.5-MoE": "#8C564B",
}
res = {m: json.loads((RUN / "moe_analysis" / f"moe_analysis_{k}.json").read_text())
       for m, k in zip(ORDER, ['switch_8', 'mixtral_8x7b', 'qwen_moe', 'deepseek_16b', 'olmoe_7b', 'phi_moe'])}

for m in ORDER:
    s = lw[m]["summary"]
    print(f"  {m:<14} {s['n_interpretable_layers']:>2} layers  "
          f"aggregate={lw[m]['aggregate_gini']:.3f}  "
          f"per-layer mean={s['gini_mean']:.3f} "
          f"({s['gini_min']:.3f}-{s['gini_max']:.3f})  r_depth={s['gini_depth_correlation']:+.2f}")

fig = plt.figure(figsize=(21, 15))
gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1],
              hspace=0.80, wspace=0.30,
              left=0.055, right=0.965, top=0.915, bottom=0.085)


def depths(m):
    return np.array([l["depth"] for l in lw[m]["per_layer"]], dtype=float)


def rel_depth(m):
    d = depths(m)
    return d / d.max() if d.max() > 0 else d


# ── a: per-layer Gini vs depth ────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
for m in ORDER:
    g = np.array([l["gini"] for l in lw[m]["per_layer"]])
    ax.plot(rel_depth(m), g, "o-", color=COLOR[m], lw=2.4, markersize=7,
            label=f"{m}  ($r$ = {lw[m]['summary']['gini_depth_correlation']:+.2f})")
    ax.axhline(lw[m]["aggregate_gini"], color=COLOR[m], ls=":", lw=1.6, alpha=0.75)
ax.axhline(BRAIN, color="#C0392B", ls="--", lw=2.2,
           label=f"Cortex ({BRAIN:.3f})")
ax.set_xlabel("Relative depth in the model")
ax.set_ylabel("Routing concentration (Gini)")
ax.set_ylim(0, 1.0)
ax.grid(alpha=0.25)
ax.set_title("Routing concentration by depth")
ax.legend(fontsize=F.LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, columnspacing=1.1, handletextpad=0.4)
ax.text(0.985, 0.62,
        "dotted = each model's aggregate,\npooled over its layers",
        transform=ax.transAxes, ha="right", va="center", fontsize=F.ANNOT - 2,
        color="#555555")

# ── b: effective expert fraction vs depth ─────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
for m in ORDER:
    f_eff = np.array([l["effective_fraction"] for l in lw[m]["per_layer"]]) * 100
    ax.plot(rel_depth(m), f_eff, "o-", color=COLOR[m], lw=2.4, markersize=7, label=m)
ax.axhline(100, color="grey", ls="--", lw=1.6, label="All experts used equally")
ax.set_xlabel("Relative depth in the model")
ax.set_ylabel("Experts effectively in use (%)")
ax.set_ylim(0, 108)
ax.grid(alpha=0.25)
ax.set_title("Effective expert usage by depth")
ax.legend(fontsize=F.LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, columnspacing=1.1, handletextpad=0.4)

# ── c: category selectivity vs depth ──────────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
for m in ORDER:
    sel = np.array([l["selectivity_over_uniform"] for l in lw[m]["per_layer"]])
    ax.plot(rel_depth(m), sel, "o-", color=COLOR[m], lw=2.4, markersize=7,
            label=f"{m}  (mean {sel.mean():.2f}$\\times$)")
ax.axhline(1.0, color="grey", ls="--", lw=1.8, label="Chance (uniform over 7 categories)")
ax.set_xlabel("Relative depth in the model")
ax.set_ylabel("Category selectivity ($\\times$ chance)")
ax.set_ylim(0, 4)
ax.grid(alpha=0.25)
ax.set_title("Category selectivity by depth")
ax.legend(fontsize=F.LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, columnspacing=1.1, handletextpad=0.4)

# ── d: the dissociation, stated directly ──────────────────────────────────
ax = fig.add_subplot(gs[1, 0:2])
x = np.arange(len(ORDER) + 1)
gini_vals = [lw[m]["summary"]["gini_max"] for m in ORDER] + [BRAIN]
sel_vals = [np.mean([l["selectivity_over_uniform"] for l in lw[m]["per_layer"]])
            for m in ORDER] + [np.nan]
labels = ORDER + ["Human Cortex"]

w = 0.36
b1 = ax.bar(x - w / 2, gini_vals, w, color=[COLOR[m] for m in ORDER] + ["#E74C3C"],
            edgecolor="black", linewidth=1.3, label="Peak concentration (max per-layer Gini)")
ax2 = ax.twinx()
b2 = ax2.bar(x + w / 2, sel_vals, w, color="#BDC3C7", edgecolor="black",
             linewidth=1.3, hatch="//", label="Category selectivity ($\\times$ chance)")
ax2.axhline(1.0, color="grey", ls=":", lw=1.6)
ax2.set_ylabel("Category selectivity ($\\times$ chance)")
ax2.set_ylim(0, 4)

for xi, v in zip(x, gini_vals):
    ax.text(xi - w / 2, v + 0.02, f"{v:.2f}", ha="center",
            fontsize=F.LABEL, fontweight="bold")
for xi, v in zip(x, sel_vals):
    if not np.isnan(v):
        ax2.text(xi + w / 2, v + 0.08, f"{v:.2f}$\\times$", ha="center",
                 fontsize=F.LABEL, fontweight="bold")
ax.axhline(BRAIN, color="#C0392B", ls="--", lw=1.8, alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Peak concentration (Gini)")
ax.set_ylim(0, 1.0)
ax.set_title("Peak concentration vs. category selectivity", pad=14)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=F.LEGEND - 1, loc="upper left")

# ── e: multi-metric radar (moved here from the old Figure 2d) ─────────────
ax = fig.add_subplot(gs[1, 2], projection="polar")
metrics = ["Gini\n(sparsity)", "Entropy\nsparsity", "Concentration\nratio",
           "Mean\nselectivity"]
ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
ang += ang[:1]
for m in ORDER:
    r = res[m]
    s, sp = r["sparsity_metrics"], r["specialization_summary"]
    v = [s["gini"], s["entropy_sparsity"], s["concentration_ratio"],
         sp["mean_selectivity"]]
    v += v[:1]
    ax.plot(ang, v, "o-", lw=2.2, markersize=6, color=COLOR[m], label=m)
    ax.fill(ang, v, color=COLOR[m], alpha=0.12)
ax.set_xticks(ang[:-1])
ax.set_xticklabels(metrics, fontsize=F.TICK - 1)
ax.tick_params(axis="y", labelsize=F.TICK - 3)
ax.set_title("Aggregate routing metrics", fontsize=F.TITLE, pad=42)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3,
          fontsize=F.LEGEND - 3, frameon=False)

for lab, xx, yy in [("a", 0.006, 0.965), ("b", 0.336, 0.965), ("c", 0.666, 0.965),
                    ("d", 0.006, 0.435), ("e", 0.666, 0.435)]:
    fig.text(xx, yy, lab, fontsize=F.PANEL, fontweight="bold", va="center")

fig.savefig(OUT / "fig4_layerwise.pdf", bbox_inches="tight")
plt.close(fig)
print(f"\n  ✓ fig4_layerwise.pdf "
      f"({(OUT / 'fig4_layerwise.pdf').stat().st_size // 1024} KB)")
print(f"\n  峰值集中度 vs 皮层 {BRAIN:.3f}:")
for m, g, s in zip(ORDER, gini_vals, sel_vals):
    print(f"    {m:<14} max per-layer Gini={g:.3f}   selectivity={s:.2f}x chance")
