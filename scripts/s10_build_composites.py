"""Figures 2 and 4 -- MoE routing, and the cross-domain comparison.

  fig3_moe.pdf          a/b/c, three panels per row, one column per architecture
  fig5_crossdomain.pdf  a/b/c, cortex against the three models

Both were previously hand-assembled in PowerPoint from panels drawn on the N = 20
cohort and the faulty router extraction, so they plotted Switch Gini 0.244 while the
revised Table 4 reports 0.122. Building them from the result JSONs means they cannot
drift from the tables again.

The multi-metric radar that used to be Figure 2d has moved to Figure 3 (layer-resolved
routing), where it sits with the other per-model summaries. A single radar hanging off
a row of three-panel groups made for a lopsided figure, and the layer-resolved section
-- the substantive new analysis in this revision -- had no figure of its own.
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

RUN = ROOT / "results" / "run_20260419_182908"
OUT = ROOT / "papers" / "journal_TST_Tsinghua"

MODELS = ['switch_8', 'mixtral_8x7b', 'qwen_moe', 'deepseek_16b', 'olmoe_7b', 'phi_moe']
CATS = ["scientific", "social", "emotional", "procedural",
        "narrative", "mathematical", "risk_decision"]
CAT_LABELS = ["Scientific", "Social", "Emotional", "Procedural",
              "Narrative", "Mathematical", "Risk Decision"]
CAT_COLORS = ["#4A90D9", "#E8544B", "#9B59B6", "#2ECC71",
              "#F0A030", "#1ABC9C", "#E67E22"]
TOP_N = 20

res = {m: json.loads((RUN / "moe_analysis" / f"moe_analysis_{m}.json").read_text())
       for m in MODELS}
for m in MODELS:
    r = res[m]
    print(f"  {r['model']['short_name']:<14} Gini={r['sparsity_metrics']['gini']:.3f}  "
          f"E={r['n_experts']}")


def cat_expert_matrix(r):
    """(7 categories x n_experts) activation counts, summed over layers."""
    M = np.zeros((len(CATS), r["n_experts"]))
    for i, c in enumerate(CATS):
        for _layer, counts in r["per_category_layer_expert_counts"][c].items():
            for e, n in counts.items():
                M[i, int(e)] += n
    return M


def shown_experts(r):
    """Experts to plot, always ranked by activation frequency, busiest first.

    Switch used to be drawn in expert-ID order while Qwen and DeepSeek were drawn in
    frequency order, so the same axis meant two different things in one figure. One
    rule now. Ranking also earns its keep: the busiest experts sit on the left, and
    panel b shows they are no more category-selective than the rest.
    """
    freq = np.array([r["expert_frequency"][str(e)] for e in range(r["n_experts"])])
    order = np.argsort(freq)[::-1]
    return order if r["n_experts"] <= 8 else order[:TOP_N]


def expert_axis_label(r, idx):
    """Say what the axis is ranked by, and how much of the traffic is off-screen."""
    if len(idx) == r["n_experts"]:
        return "Expert, ranked by activation frequency"
    freq = np.array([r["expert_frequency"][str(e)] for e in idx])
    return (f"Expert, ranked by activation frequency\n"
            f"({len(idx)} busiest of {r['n_experts']}; "
            f"{freq.sum() * 100:.0f}% of all activations)")



def expert_ticklabels(idx):
    """Tick labels for the expert axis. With 20 experts the labels collide, so only
    every other one is written; the ticks themselves all stay."""
    step = 2 if len(idx) > 8 else 1
    return [f"E{e}" if k % step == 0 else "" for k, e in enumerate(idx)]


# ══════════════════════════════════════════════════════════════════════════
# Figure 2 -- MoE routing.  Clean 3 x 3: every row has one panel per model.
# ══════════════════════════════════════════════════════════════════════════
# Figure 3 -- MoE routing.  Six models: three panel-type sections (a/b/c), each a
# 2x3 grid of models (models 0-2 top, 3-5 below).
# ══════════════════════════════════════════════════════════════════════════
NROW, NCOL = 2, 3  # models per section


def cell(section_base, k):
    """GridSpec slot for model k in a standalone 2-row section figure."""
    return gs[k // NCOL, k % NCOL]


_F_bump = ['TITLE', 'LABEL', 'TICK', 'LEGEND', 'CELL', 'PANEL', 'ANNOT']
_F_saved = {a: getattr(F, a) for a in _F_bump if hasattr(F, a)}
for _a in _F_saved:
    setattr(F, _a, _F_saved[_a] + 2)
fig = plt.figure(figsize=(21, 13))
gs = GridSpec(2, 3, figure=fig, hspace=0.85, wspace=0.28,
              left=0.05, right=0.95, top=0.90, bottom=0.06)

# ── a: polar expert-activation frequency ──────────────────────────────────
for k, m in enumerate(MODELS):
    r = res[m]
    ax = fig.add_subplot(cell(0, k), projection="polar")
    idx = shown_experts(r)
    freq = np.array([r["expert_frequency"][str(e)] for e in idx])
    uni = 1.0 / r["n_experts"]
    theta = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
    shades = plt.cm.Blues(0.35 + 0.55 * (freq - freq.min()) / (np.ptp(freq) + 1e-12))
    ax.bar(theta, freq, width=2 * np.pi / len(idx) * 0.85, color=shades,
           edgecolor="white", linewidth=0.9)
    ax.plot(np.linspace(0, 2 * np.pi, 200), [uni] * 200, "--",
            color="red", linewidth=2.2, label=f"Uniform ({uni:.4f})")
    ax.set_xticks(theta)
    ax.set_xticklabels(expert_ticklabels(idx), fontsize=F.TICK - 2)
    top = max(freq.max() * 1.35, uni * 1.5)
    ax.set_ylim(0, top)
    ticks = np.linspace(0, top, 4)[1:]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:.3f}" for v in ticks], fontsize=F.TICK - 4)
    ax.set_rlabel_position(112)
    for lbl in ax.get_yticklabels():
        lbl.set_bbox(dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.2))
    ttl = "Expert activation frequency"
    if len(idx) < r["n_experts"]:
        ttl += f" ({len(idx)} busiest of {r['n_experts']})"
    ax.set_title(f"{r['model']['short_name']}\n{ttl}\n"
                 f"Gini = {r['sparsity_metrics']['gini']:.3f}",
                 fontsize=F.TITLE, pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=F.LEGEND - 3)

fig.savefig(OUT / "fig3a_moe.pdf", bbox_inches="tight")
plt.close(fig)
print(f"  \u2713 fig3a_moe.pdf ({(OUT / 'fig3a_moe.pdf').stat().st_size // 1024} KB)")

fig = plt.figure(figsize=(21, 11))
gs = GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.32,
              left=0.05, right=0.94, top=0.90, bottom=0.15)
# ── b: stacked category distribution per expert ───────────────────────────
for k, m in enumerate(MODELS):
    r = res[m]
    ax = fig.add_subplot(cell(2, k))
    idx = shown_experts(r)
    M = cat_expert_matrix(r)[:, idx]
    frac = M / (M.sum(axis=0, keepdims=True) + 1e-12)
    bottom = np.zeros(len(idx))
    show_leg = (k == NCOL - 1)   # rightmost of the top model-row
    for i, (lab, col) in enumerate(zip(CAT_LABELS, CAT_COLORS)):
        ax.bar(range(len(idx)), frac[i], bottom=bottom, color=col,
               width=0.84, label=lab if show_leg else None)
        bottom += frac[i]
    ax.set_xticks(range(len(idx)))
    ax.set_xticklabels(expert_ticklabels(idx), fontsize=F.TICK - 2)
    ax.set_ylim(0, 1.09)
    if k % NCOL == 0:
        ax.set_ylabel("Category distribution")
    ax.set_xlabel(expert_axis_label(r, idx), fontsize=F.LABEL - 3)
    sel = r["specialization_summary"]["mean_selectivity"] * 7
    ax.set_title(f"{r['model']['short_name']}\n"
                 f"Category specialization ({sel:.2f}$\\times$ uniform)",
                 fontsize=F.TITLE)
from matplotlib.patches import Patch as _Patch
_bhandles = [_Patch(facecolor=c, label=l) for l, c in zip(CAT_LABELS, CAT_COLORS)]
fig.legend(handles=_bhandles, title="Input category", ncol=7,
           loc="lower center", bbox_to_anchor=(0.5, 0.01),
           fontsize=F.LEGEND, title_fontsize=F.LEGEND + 1, frameon=False)

fig.savefig(OUT / "fig3b_moe.pdf", bbox_inches="tight")
plt.close(fig)
print(f"  \u2713 fig3b_moe.pdf ({(OUT / 'fig3b_moe.pdf').stat().st_size // 1024} KB)")

fig = plt.figure(figsize=(21, 11))
gs = GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.42,
              left=0.05, right=0.92, top=0.88, bottom=0.10)
# ── c: category x expert routing heatmaps ─────────────────────────────────
for k, m in enumerate(MODELS):
    r = res[m]
    ax = fig.add_subplot(cell(4, k))
    idx = shown_experts(r)
    M = cat_expert_matrix(r)[:, idx]
    row = M / (M.sum(axis=1, keepdims=True) + 1e-12)
    im = ax.imshow(row, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(idx)))
    ax.set_xticklabels(expert_ticklabels(idx), fontsize=F.TICK - 2)
    ax.set_yticks(range(len(CATS)))
    ax.set_yticklabels(CAT_LABELS if k % NCOL == 0 else [""] * len(CATS))
    ax.set_xlabel(expert_axis_label(r, idx), fontsize=F.LABEL - 3)
    if k % NCOL == 0:
        ax.set_ylabel("Input category")
    ax.set_title(r["model"]["short_name"], fontsize=F.TITLE)
    cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.ax.tick_params(labelsize=F.TICK - 2)

fig.savefig(OUT / "fig3c_moe.pdf", bbox_inches="tight")
plt.close(fig)
print(f"  \u2713 fig3c_moe.pdf ({(OUT / 'fig3c_moe.pdf').stat().st_size // 1024} KB)")

# ══════════════════════════════════════════════════════════════════════════
# Figure 4 -- cortex vs the three models
# ══════════════════════════════════════════════════════════════════════════
import pickle

NEU = RUN / "neuroscience"
group = json.loads((NEU / "group_level_routing.json").read_text())
brain_gini = group["aggregate_sparsity_gini"]["mean"]
tn = pickle.loads((NEU / "task_network_matrix.pkl").read_bytes())
ts = pickle.loads((NEU / "task_similarity_matrix.pkl").read_bytes())
print(f"  brain Gini = {brain_gini:.4f}")

fig = plt.figure(figsize=(22, 20))
# 15-column grid with dedicated spacer columns (7 and 3/7/11) so that panel
# b's y tick labels and the c matrices' y tick labels land in their own
# gutters instead of overlapping the neighbouring panel.
gs = GridSpec(3, 15, figure=fig, height_ratios=[1.35, 1, 1],
              hspace=0.55, wspace=0.40,
              left=0.06, right=0.95, top=0.95, bottom=0.05)

# ── a: Gini, cortex vs MoE ────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0:7])
names = [res[m]["model"]["short_name"] for m in MODELS] + ["Human Cortex"]
vals = [res[m]["sparsity_metrics"]["gini"] for m in MODELS] + [brain_gini]
cols = [res[m]["model"]["color"] for m in MODELS] + ["#E74C3C"]
bars = ax.bar(names, vals, color=cols, alpha=0.88, edgecolor="black", linewidth=1.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.013, f"{v:.3f}",
            ha="center", fontsize=F.LABEL, fontweight="bold")
ax.axhline(brain_gini, color="#E74C3C", ls="--", lw=1.6, alpha=0.55)
ax.set_ylim(0, 0.6)
ax.set_ylabel("Gini coefficient (sparsity)")
ax.set_xticklabels(names, rotation=25, ha="right")
ax.set_title("Aggregate sparsity: cortex vs MoE models")
ratio = brain_gini / np.mean([res[m]["sparsity_metrics"]["gini"] for m in MODELS])
ax.annotate(f"Cortex is {ratio:.1f}$\\times$ more concentrated\nthan the MoE average",
            xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top",
            fontsize=F.ANNOT,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF9E7",
                      edgecolor="#F39C12"))

# ── b: brain task x network routing ───────────────────────────────────────
ax = fig.add_subplot(gs[0, 8:15])
im = ax.imshow(tn["overall"], aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(tn["networks"])))
ax.set_xticklabels(tn["networks"], rotation=45, ha="right")
ax.set_yticks(range(len(tn["tasks"])))
ax.set_yticklabels(tn["tasks"])
ax.set_xlabel("Functional network")
ax.set_ylabel("Task")
ax.set_title("Cortex: task-network routing probability")
cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=F.TICK - 1)

# ── c: similarity structure, cortex + six models (4+3) ────────────────────
def tri(ax, M, labels, title):
    Mm = np.ma.masked_where(np.triu(np.ones_like(M, bool), k=1), M)
    im = ax.imshow(Mm, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(M.shape[0]):
        for j in range(i + 1):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=F.CELL - 2,
                    color="white" if abs(M[i, j]) > 0.55 else "black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=F.TICK - 3)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=F.TICK - 3)
    ax.set_title(title, fontsize=F.TITLE - 2)
    return im

# seven slots (cortex + six models): 4 across row 1, 3 across row 2,
# one spacer column between neighbours for the y tick labels
slots = [gs[1, 0:3], gs[1, 4:7], gs[1, 8:11], gs[1, 12:15],
         gs[2, 0:3], gs[2, 4:7], gs[2, 8:11]]

axes_c = [fig.add_subplot(s) for s in slots]
off_b = ts["matrix"][np.triu_indices(7, 1)]
tri(axes_c[0], ts["matrix"], ts["tasks"],
    f"Cortex: task similarity\nmean off-diag. $r$ = {off_b.mean():.2f}")

im = None
for k, m in enumerate(MODELS):
    r = res[m]
    M = cat_expert_matrix(r)
    M = M / (M.sum(axis=1, keepdims=True) + 1e-12)
    C = np.corrcoef(M)
    off = C[np.triu_indices(7, 1)]
    im = tri(axes_c[k + 1], C, CAT_LABELS,
             f"{r['model']['short_name']}: category similarity\n"
             f"mean off-diag. $r$ = {off.mean():.2f}")

# colorbar in the empty fourth slot of row 2 (below the Qwen matrix),
# matched to the height of the row-2 matrices
x_slot = axes_c[3].get_position()   # row-1 fourth matrix: x range of the slot
y_slot = axes_c[6].get_position()   # a row-2 matrix: y range to align with
cax = fig.add_axes([x_slot.x0 + 0.015, y_slot.y0 + 0.01,
                    0.011, y_slot.height * 0.85])
cb = plt.colorbar(im, cax=cax)
cb.set_label("Correlation", fontsize=F.LABEL - 1)
cax.tick_params(labelsize=F.TICK - 2)

for lab, x, y in [("a", 0.008, 0.955), ("b", 0.52, 0.955), ("c", 0.008, 0.635)]:
    fig.text(x, y, lab, fontsize=F.PANEL, fontweight="bold", va="center")

fig.savefig(OUT / "fig5_crossdomain.pdf", bbox_inches="tight")
plt.close(fig)
print(f"  ✓ fig5_crossdomain.pdf "
      f"({(OUT / 'fig5_crossdomain.pdf').stat().st_size // 1024} KB)")

print("\n  一致性检查（图注必须与这些数字相符）:")
for m in MODELS:
    r = res[m]
    M = cat_expert_matrix(r)
    M = M / (M.sum(axis=1, keepdims=True) + 1e-12)
    off = np.corrcoef(M)[np.triu_indices(7, 1)]
    nexp = M.shape[1]
    unif = 1.0 / nexp
    tv = float((0.5 * np.abs(M - unif).sum(axis=1)).mean())
    maxrel = float((M.max(axis=1) * nexp).mean())
    print(f"    {r['model']['short_name']:<14} Gini={r['sparsity_metrics']['gini']:.3f}  "
          f"pooled selectivity={r['specialization_summary']['mean_selectivity'] * 7:.2f}x  "
          f"mean category r={off.mean():.2f}  "
          f"profile TV-from-uniform={tv:.3f}  busiest-expert={maxrel:.2f}x-uniform")
print(f"    {'Cortex':<14} Gini={brain_gini:.3f}  ratio={ratio:.2f}x  "
      f"mean task r={off_b.mean():.2f}")
