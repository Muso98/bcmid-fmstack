"""Figures for the final (stacking) version. Inputs: <work>/final/*.csv and <work>/final/stats/*. Outputs: figures_v3/*.png|pdf"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix
F, S, OUT = WORK + "/final", WORK + "/final/stats", _os.path.join(ROOT, "results", "figures"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2})
CLS = ["Routine (BI-RADS 1–2)", "Indeterminate (0, 3)", "Positive (4–6)"]
def save(fig, n):
    for e in ("png", "pdf"): fig.savefig(f"{OUT}/{n}.{e}")
    plt.close(fig)
P = {k: pd.read_csv(f"{F}/{k}.csv")[["p0", "p1", "p2"]].values for k in ["stack2", "stack3", "lr_concat", "mlp_concat", "cnn_concat", "lr_sig", "lr_mc", "lr_dino_mg"]}
y = pd.read_csv(f"{F}/stack2.csv").y.values
T = pd.read_csv(f"{S}/table_metrics.csv").set_index("key")

# ---------------- Fig 2: overall comparison (dot + CI), proposed highlighted
order = ["cnn_mg", "cnn_us", "cnn_mean", "cnn_concat", "mlp_mg", "mlp_us", "mlp_mean", "mlp_concat",
         "lr_mc", "lr_dino_mg", "lr_sig", "lr_concat", "concept", "stack2", "stack3"]
fig, ax = plt.subplots(figsize=(6.6, 5.2))
for i, k in enumerate(order[::-1]):
    r = T.loc[k]; col = BLUE if k.startswith("stack") else GREY; ms = 8 if k.startswith("stack") else 6
    ax.plot([r.macro_lo, r.macro_hi], [i, i], color=col, lw=2, solid_capstyle="round", alpha=0.9)
    ax.plot(r.macro_auroc, i, "o", ms=ms, color=col, mec="white", mew=1.5, zorder=3)
    ax.text(r.macro_hi + 0.006, i, f"{r.macro_auroc:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(order))); ax.set_yticklabels([T.loc[k, "model"] for k in order[::-1]], fontsize=8)
ax.axvline(0.759, color=ORANGE, lw=1.2, ls="--"); ax.text(0.759, len(order) - 0.3, " Nouman & Haraguchi 2026 (0.759)", color=INK2, fontsize=7.5, va="bottom")
for yy in (1.5, 2.5, 6.5, 10.5): ax.axhline(yy, color=GRID, lw=0.8)
ax.set_xlim(0.6, 0.95); ax.set_ylim(-0.7, len(order) + 0.2); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Macro AUROC (95% patient-cluster bootstrap CI)")
ax.set_title("Internal validation on BCMID (5-fold × 3 seeds, pooled out-of-fold)", loc="left", fontsize=9.5)
save(fig, "fig2_overall")

# ---------------- Fig 3: modality complementarity per class
ser = [("lr_mc", "MG only (Mammo-CLIP)", ORANGE), ("lr_sig", "US only (MedSigLIP)", AQUA),
       ("lr_concat", "Early fusion (concat)", GREY), ("stack2", "FM-Stack (late, class-wise)", BLUE)]
cols = ["auc_routine", "auc_indet", "auc_pos"]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for j, (k, lab, c) in enumerate(ser):
    xs = np.arange(3) + (j - 1.5) * 0.17
    ax.plot(xs, T.loc[k, cols].values.astype(float), "o", ms=8, color=c, mec="white", mew=1.5, label=lab, zorder=3)
    for x, v in zip(xs, T.loc[k, cols].values.astype(float)):
        ax.plot([x, x], [0.5, v], color=c, lw=1.2, alpha=0.5)
ax.set_xticks(range(3)); ax.set_xticklabels(CLS); ax.set_ylim(0.5, 1.0); ax.set_ylabel("One-vs-rest AUROC")
ax.grid(axis="x", visible=False); ax.legend(ncol=2, fontsize=8, loc="upper left")
v_mg = float(T.loc["lr_mc", "auc_indet"]); v_us = float(T.loc["lr_sig", "auc_indet"])
ax.annotate(f"Indeterminate: MG {v_mg:.2f}, US {v_us:.2f}\nUS carries this class; MG carries Positive", xy=(1 - 0.255, v_mg), xytext=(1.25, 0.57), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
save(fig, "fig3_complementarity")

# ---------------- Fig 4: ROC per class
ser = [("stack3", "FM-Stack+", AQUA), ("stack2", "FM-Stack", BLUE), ("lr_concat", "FM early fusion", ORANGE), ("cnn_concat", "CNN fusion", GREY)]
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True)
for c, ax in enumerate(axs):
    for k, lab, col in ser:
        fpr, tpr, _ = roc_curve(y == c, P[k][:, c]); a = T.loc[k, cols[c]]
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{lab} ({a:.3f})")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--"); ax.set_title(CLS[c], loc="left", fontsize=9)
    ax.set_xlabel("1 − specificity"); ax.legend(fontsize=7, loc="lower right"); ax.set_aspect("equal")
axs[0].set_ylabel("Sensitivity")
save(fig, "fig4_roc")

# ---------------- Fig 5: subgroups
Sg = pd.read_csv(f"{S}/table_subgroups.csv")
subs = ["All", "Scanner A", "Acquired ≤2020", "Scanner A & ≤2020"]
ser = [("FM-Stack+ · MG×2+US", "FM-Stack+", AQUA), ("FM-Stack · MG+US (proposed)", "FM-Stack", BLUE),
       ("FM-MLP · MG+US (concat)", "FM-MLP early fusion", ORANGE), ("CNN · MG+US (concat)", "CNN fusion", GREY)]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for j, (m, lab, c) in enumerate(ser):
    v = [Sg[(Sg.subset == s) & (Sg.model == m)].macro.values[0] for s in subs]
    ax.plot(np.arange(4) + (j - 1.5) * 0.15, v, "o", ms=8, color=c, mec="white", mew=1.5, label=lab)
ns = [f"{s}\n(n={Sg[Sg.subset == s].n.values[0]}, pos={Sg[Sg.subset == s].n_pos.values[0]})" for s in subs]
ax.set_xticks(range(4)); ax.set_xticklabels(ns, fontsize=8); ax.set_ylabel("Macro AUROC"); ax.set_ylim(0.65, 0.9)
ax.grid(axis="x", visible=False); ax.legend(ncol=2, fontsize=8, loc="lower left")
save(fig, "fig5_subgroups")

# ---------------- Fig 6: confusion (stack2) + reliability + decision curve
fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.3))
cm = confusion_matrix(y, P["stack2"].argmax(1)); cmn = cm / cm.sum(1, keepdims=True)
ax = axs[0]; im = ax.imshow(cmn, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#1c5cab"]), vmin=0, vmax=1)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.55 else INK)
short = ["Routine", "Indet.", "Positive"]; ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(short); ax.set_yticklabels(short)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False); ax.set_title("a  FM-Stack confusion (argmax)", loc="left", fontsize=9)
ax = axs[1]; cal = json.load(open(f"{S}/calibration.json"))
for k, lab, c in (("stack2", "FM-Stack", BLUE), ("cnn_concat", "CNN fusion", GREY)):
    conf, ok = P[k].max(1), (P[k].argmax(1) == y); b = np.linspace(0, 1, 11); xs, ys = [], []
    for lo, hi in zip(b[:-1], b[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5: xs.append(conf[m].mean()); ys.append(ok[m].mean())
    ax.plot(xs, ys, "-o", color=c, ms=5, label=f"{lab} (ECE {cal[k]['ece']:.3f})")
ax.plot([0, 1], [0, 1], color=GRID, ls="--", lw=1); ax.set_xlabel("Confidence (top class)"); ax.set_ylabel("Accuracy")
ax.legend(fontsize=7.5, loc="upper left"); ax.set_title("b  Reliability", loc="left", fontsize=9); ax.set_aspect("equal")
ax = axs[2]; d = json.load(open(f"{S}/decision_curve.json")); th = np.array(d["threshold"])
ax.plot(th, d["stack2"], color=BLUE, label="FM-Stack"); ax.plot(th, d["stack3"], color=AQUA, label="FM-Stack+")
ax.plot(th, d["cnn_concat"], color=GREY, label="CNN fusion"); ax.plot(th, d["treat_all"], color=ORANGE, lw=1.2, ls="--", label="Biopsy all")
ax.axhline(0, color=INK2, lw=0.8, label="Biopsy none"); ax.set_ylim(-0.05, 0.22); ax.set_xlabel("Threshold probability (positive)")
ax.set_ylabel("Net benefit"); ax.legend(fontsize=7.5); ax.set_title("c  Decision curve, BI-RADS 4–6", loc="left", fontsize=9)
plt.tight_layout(); save(fig, "fig6_clinical")
print("figures in", OUT)
