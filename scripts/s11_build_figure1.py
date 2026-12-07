"""Figures 1 and 2 -- group-level cortical routing, N = 100.

  fig1_cortex.pdf   a-e, the metrics (full width)
  fig2_brains.pdf   the seven glass brains, stacked (single column)

The submitted Figure 1 was built entirely on the high/low-efficiency split, which was
circular, so it went out with that analysis and the paper was left with no picture of
the brain data it is about. Several of its panels never depended on the split; those
are rebuilt here on N = 100, with the bootstrap CIs the reviewers asked for and a
Lorenz curve that says what Gini = 0.442 actually means.

The glass brains are a figure of their own: seven of them crammed into a corner of
another figure is not a figure, it is a thumbnail sheet. Stacked down one column they
get the full page height. They are drawn into the figure's own axes by nilearn, so the
page stays vector.
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.gridspec import GridSpec
from nilearn import plotting
from nilearn.maskers import NiftiLabelsMasker
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from configs import config
import figstyle as F

F.apply()

RUN = ROOT / "results" / "run_20260419_182908"
NEU = RUN / "neuroscience"
OUT = ROOT / "papers" / "journal_TST_Tsinghua"

am = pickle.loads((NEU / "activation_matrix.pkl").read_bytes())
A, TASKS, N_PARC = am["data"], am["tasks"], am["n_parcels"]
group = json.loads((NEU / "group_level_routing.json").read_text())
tn = pickle.loads((NEU / "task_network_matrix.pkl").read_bytes())
tsim = pickle.loads((NEU / "task_similarity_matrix.pkl").read_bytes())

N_SUB, N_TASK, _ = A.shape
agg = group["aggregate_sparsity_gini"]
print(f"  N={N_SUB} x {N_TASK} tasks x {N_PARC} parcels;  Gini={agg['mean']:.4f} "
      f"95% CI {agg['ci95']}")

PRETTY = {"WM": "Working Memory", "MOTOR": "Motor", "LANGUAGE": "Language",
          "SOCIAL": "Social Cognition", "RELATIONAL": "Relational Processing",
          "EMOTION": "Emotion", "GAMBLING": "Gambling"}

# ══════════════════════════════════════════════════════════════════════════
# Figure 1 -- the metrics
# ══════════════════════════════════════════════════════════════════════════
# A 10-column grid so d can be wider than e. On a 2-column grid the two sat the
# same width with a canyon between them; d is a 7x7 matrix with long task names and
# wants the room, e is a lower triangle and does not.
_F_bump = ['TITLE', 'LABEL', 'TICK', 'LEGEND', 'CELL', 'PANEL', 'ANNOT']
_F_saved = {a: getattr(F, a) for a in _F_bump if hasattr(F, a)}
for _a in _F_saved:
    setattr(F, _a, _F_saved[_a] + 2)
F.apply()
fig = plt.figure(figsize=(20, 19))
gs = GridSpec(3, 20, figure=fig, height_ratios=[1.0, 0.95, 1.0],
              hspace=0.48, wspace=1.10,
              left=0.055, right=0.965, top=0.945, bottom=0.065)

# ── a: per-task Gini with bootstrap CIs ───────────────────────────────────
ax = fig.add_subplot(gs[0, 0:10])
keys = list(group["per_task"].keys())
means = np.array([group["per_task"][t]["mean_gini"] for t in keys])
lo = np.array([group["per_task"][t]["ci95"][0] for t in keys])
hi = np.array([group["per_task"][t]["ci95"][1] for t in keys])
y = np.arange(len(keys))[::-1]

ax.axvspan(agg["ci95"][0], agg["ci95"][1], color=F.ACCENT, alpha=0.13, zorder=0)
ax.axvline(agg["mean"], color=F.ACCENT, ls="--", lw=1.8, zorder=1,
           label=f"All tasks: {agg['mean']:.3f}\n"
                 f"95% CI [{agg['ci95'][0]:.3f}, {agg['ci95'][1]:.3f}]")
ax.errorbar(means, y, xerr=[means - lo, hi - means], fmt="o", color=F.BLUE,
            markersize=11, capsize=6, lw=2.4, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([PRETTY[t] for t in keys])
ax.set_xlabel("Activation sparsity (Gini)")
ax.set_xlim(0.405, 0.475)
ax.grid(axis="x", alpha=0.25)
ax.set_title("Cortical sparsity is stable across tasks\n"
             f"$N$ = {N_SUB}, 10,000 bootstrap resamples")
# lower right is where Emotion sits (0.4595, the rightmost point); the legend
# box was covering its marker
ax.legend(loc="lower left", framealpha=0.95)

# ── b: Lorenz curve ───────────────────────────────────────────────────────
# Average the per-(subject, task) Lorenz curves, do NOT take the Lorenz curve of the
# averaged profile. Averaging 100 subjects x 7 tasks first washes the concentration
# out: that profile has Gini 0.154, not the 0.442 this panel is about, and it would
# put the quietest half of cortex at 39% of the signal instead of 19%. The mean of the
# curves has the mean of the Ginis, which is the number the paper reports.
ax = fig.add_subplot(gs[0, 10:20])
x = np.linspace(0, 1, N_PARC + 1)
_curves = []
for _s in range(N_SUB):
    for _t in range(N_TASK):
        v = np.sort(np.abs(A[_s, _t]))
        _curves.append(np.concatenate([[0], np.cumsum(v) / v.sum()]))
cum = np.mean(_curves, axis=0)
_gini_of_curve = 1 - 2 * np.trapz(cum, x)
print(f"  Lorenz 曲线的 Gini = {_gini_of_curve:.4f}  (应等于报告的 {agg['mean']:.4f})")

ax.plot([0, 1], [0, 1], "--", color="grey", lw=1.8, label="Uniform routing (Gini = 0)")
ax.plot(x, cum, color=F.BLUE, lw=3.2, label=f"Cortex (Gini = {agg['mean']:.3f})")
ax.fill_between(x, cum, x, color=F.BLUE, alpha=0.16)

share50 = float(np.interp(0.5, x, cum))
ax.plot([0.5, 0.5], [0, share50], ":", color=F.ACCENT, lw=1.8)
ax.plot([0, 0.5], [share50, share50], ":", color=F.ACCENT, lw=1.8)
ax.annotate(f"the quietest 50% of parcels\ncarry {share50 * 100:.0f}% of activation",
            xy=(0.5, share50), xytext=(0.06, 0.68), fontsize=F.ANNOT, color=F.ACCENT,
            arrowprops=dict(arrowstyle="->", color=F.ACCENT, lw=1.6))
ax.set_xlabel("Cumulative share of parcels (ranked)")
ax.set_ylabel("Cumulative share of activation")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(alpha=0.22)
ax.set_title("What Gini = 0.442 means\nA minority of parcels carries most of the signal",
             )
ax.legend(loc="upper left")
print(f"  Lorenz: quietest 50% carry {share50 * 100:.1f}%")

# ── c: task x parcel activation, clustered ────────────────────────────────
ax = fig.add_subplot(gs[1, 0:20])
M = A.mean(axis=0)
Mz = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)
order = dendrogram(linkage(pdist(Mz.T), method="ward"), no_plot=True)["leaves"]
im = ax.imshow(Mz[:, order], aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
ax.set_yticks(range(N_TASK))
ax.set_yticklabels([PRETTY[t] for t in TASKS])
ax.set_xticks([])
ax.set_xlabel(f"Cortical parcel (HCP-MMP1.0, {N_PARC} parcels, hierarchically clustered)")
ax.set_title(f"Task-differentiated cortical activation "
             f"($N$ = {N_SUB} subjects $\\times$ {N_TASK} tasks $\\times$ {N_PARC} parcels)",
             )
cb = plt.colorbar(im, ax=ax, fraction=0.020, pad=0.010)
cb.set_label("Activation ($z$)", fontsize=F.LABEL - 1)
cb.ax.tick_params(labelsize=F.TICK - 1)

# ── d: task x network routing ─────────────────────────────────────────────
ax = fig.add_subplot(gs[2, 0:11])
V = tn["overall"]
lim = float(np.abs(V).max())
im = ax.imshow(V, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
for i in range(len(tn["tasks"])):
    for j in range(len(tn["networks"])):
        ax.text(j, i, f"{V[i, j]:.2f}", ha="center", va="center", fontsize=F.CELL + 1,
                color="white" if abs(V[i, j]) > 0.45 * lim else "black")
ax.set_xticks(range(len(tn["networks"])))
ax.set_xticklabels(tn["networks"])
ax.set_yticks(range(len(tn["tasks"])))
ax.set_yticklabels([PRETTY[t] for t in tn["tasks"]])
ax.set_xlabel("Functional network (Yeo-7)")
ax.set_title("Each task recruits its own network profile")
cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("Activation (a.u.)", fontsize=F.LABEL - 1)
cb.ax.tick_params(labelsize=F.TICK - 1)

# ── e: task similarity ────────────────────────────────────────────────────
ax = fig.add_subplot(gs[2, 12:20])
S = tsim["matrix"]
Sm = np.ma.masked_where(np.triu(np.ones_like(S, bool), k=1), S)
im = ax.imshow(Sm, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(S.shape[0]):
    for j in range(i + 1):
        ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=F.CELL + 1,
                color="white" if abs(S[i, j]) > 0.55 else "black")
ax.set_xticks(range(len(tsim["tasks"])))
ax.set_xticklabels([PRETTY[t] for t in tsim["tasks"]], rotation=45, ha="right")
ax.set_yticks(range(len(tsim["tasks"])))
ax.set_yticklabels([PRETTY[t] for t in tsim["tasks"]])
off = S[np.triu_indices(len(tsim["tasks"]), 1)]
ax.set_title("Task routing is selective, and signed\n"
             f"(mean off-diagonal $r$ = {off.mean():.2f})")
cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("Correlation", fontsize=F.LABEL - 1)
cb.ax.tick_params(labelsize=F.TICK - 1)
print(f"  task similarity: mean off-diag r = {off.mean():.3f} "
      f"({off.min():.2f} to {off.max():.2f})")

for lab, xx, yy in [("a", 0.008, 0.958), ("b", 0.508, 0.958),
                    ("c", 0.008, 0.632), ("d", 0.008, 0.350), ("e", 0.605, 0.350)]:
    fig.text(xx, yy, lab, fontsize=F.PANEL, fontweight="bold", va="center")

fig.savefig(OUT / "fig1_cortex.pdf", bbox_inches="tight")
plt.close(fig)
print(f"\n  ✓ fig1_cortex.pdf ({(OUT / 'fig1_cortex.pdf').stat().st_size // 1024} KB)")

# ══════════════════════════════════════════════════════════════════════════
# Figure 2 -- the glass brains, stacked down a single column
# ══════════════════════════════════════════════════════════════════════════
NETWORK_KEYWORDS = {"VIS": "Vis", "SMN": "SomMot", "DAN": "DorsAttn",
                    "VAN": "SalVentAttn", "LIM": "Limbic", "FPN": "Cont",
                    "DMN": "Default"}
nii = Path.home() / "nilearn_data" / "schaefer_2018" / \
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
txt = Path.home() / "nilearn_data" / "schaefer_2018" / \
    "Schaefer2018_200Parcels_7Networks_order.txt"

task_imgs = {}
if nii.exists() and txt.exists():
    atlas = nib.load(str(nii))
    labels = [l.strip().split("\t")[1] if "\t" in l else l.strip()
              for l in txt.read_text().splitlines() if l.strip()]
    masker = NiftiLabelsMasker(labels_img=atlas, standardize=False)
    masker.fit()
    avg = A.mean(axis=0)
    net_order = config.NETWORK_ORDER
    chunk = N_PARC // len(net_order)

    def roi_values(task_act):
        net_mean = {n: float(np.nanmean(
            task_act[[i for i in range(len(task_act))
                      if net_order[min(i // chunk, len(net_order) - 1)] == n]]))
            for n in net_order}
        v = np.full(len(labels), np.nan)
        for i, lab in enumerate(labels):
            s = lab.decode() if isinstance(lab, bytes) else str(lab)
            for net, kw in NETWORK_KEYWORDS.items():
                if kw in s:
                    v[i] = net_mean[net]
                    break
        return v

    for ti, t in enumerate(TASKS):
        task_imgs[t] = masker.inverse_transform(roi_values(avg[ti]))
else:
    raise SystemExit("  ⚠ Schaefer atlas 未找到")

# Magnitude of engagement on the 'hot' scale of the submitted figure. The old code
# used a fixed threshold of 0.15, which sits above the network means of Language,
# Relational and Gambling -- those three brains rendered blank, reading as "no
# activation" when they had merely fallen under the cut. Scale it to the data.
VMAX = float(np.nanmax([np.nanmax(np.abs(np.asarray(im.dataobj)))
                        for im in task_imgs.values()]))
THRESH = 0.10 * VMAX
print(f"  glass brain: cmap=hot, vmax={VMAX:.3f}, threshold={THRESH:.3f}")

for _a, _v in _F_saved.items():
    setattr(F, _a, _v)
F.apply()
fig = plt.figure(figsize=(7.6, 12.6))
gs = GridSpec(8, 1, figure=fig, height_ratios=[1] * 7 + [0.26],
              hspace=0.22, left=0.02, right=0.98, top=0.972, bottom=0.028)

for i, t in enumerate(TASKS):
    ax = fig.add_subplot(gs[i])
    ax.axis("off")
    plotting.plot_glass_brain(
        task_imgs[t], display_mode="lyrz", colorbar=False,
        threshold=THRESH, cmap="hot", vmax=VMAX,
        title="", axes=ax, annotate=False,
    )
    ax.text(0.5, 1.02, PRETTY[t], transform=ax.transAxes, fontsize=15,
            va="bottom", ha="center", color=F.BLUE)

cax = fig.add_subplot(gs[7])
cax.axis("off")
sm = plt.cm.ScalarMappable(cmap="hot", norm=plt.Normalize(vmin=0, vmax=VMAX))
cb = fig.colorbar(sm, ax=cax, orientation="horizontal",
                  fraction=0.55, pad=0.05, aspect=26)
cb.set_label(f"Activation magnitude (a.u.); threshold {THRESH:.2f}", fontsize=13)
cb.ax.tick_params(labelsize=11)

fig.savefig(OUT / "fig2_brains.pdf", bbox_inches="tight")
plt.close(fig)
print(f"  ✓ fig2_brains.pdf ({(OUT / 'fig2_brains.pdf').stat().st_size // 1024} KB, 单栏竖排)")
