"""Fig 7: example BCMID cases (one per class); Fig 8: acquisition-era confounder analysis."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import numpy as np, pandas as pd, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_auc_score
S = WORK + "/samples"; OUT = _os.path.join(ROOT, "results", "figures")
BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
def save(fig, n):
    for e in ("png", "pdf"): fig.savefig(f"{OUT}/{n}.{e}")
    plt.close(fig)
def mg(path):
    a = np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255
    h, _ = np.histogram(a, bins=20, range=(0, 1))
    return 1 - a if (np.argmax(h) + 0.5) / 20 > 0.5 else a  # radiological convention (dark background)
rows = [("Routine (BI-RADS 2)", "1583y19", "R"), ("Indeterminate (BI-RADS 3)", "2629y19", "L"), ("Positive (BI-RADS 5)", "00074y23", "R")]
fig, axs = plt.subplots(3, 3, figsize=(6.6, 6.9), gridspec_kw=dict(width_ratios=[0.8, 0.8, 1.45], wspace=0.04, hspace=0.12))
for r, (lab, cid, side) in enumerate(rows):
    ims = [mg(f"{S}/{cid}_{side}_CC_1_s.png"), mg(f"{S}/{cid}_{side}_MLO_1_s.png"),
           np.asarray(Image.open(f"{S}/{cid}_US_{side}_1_s.png").convert("L"))]
    for c, im in enumerate(ims):
        ax = axs[r, c]; ax.imshow(im, cmap="gray", aspect="auto" if c < 2 else "equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if r == 0: ax.set_title(["MG · CC", "MG · MLO", "Ultrasound"][c], fontsize=9, color=INK)
    axs[r, 0].set_ylabel(f"{lab}\ncase {cid}", fontsize=8.5, color=INK)
save(fig, "fig7_examples")

# ---- Fig 8: era confounder
c = pd.read_csv(_os.path.join(ROOT, "splits", "case_meta.csv"), dtype={"case_id": str}).set_index("case_id")
cs = pd.read_csv(os.environ.get("BCMID_RES",WORK + "/res") + "/fm/cases.csv", dtype=str).set_index("case_id")
c["y"] = cs.birads.map({"1": 0, "2": 0, "0": 1, "3": 1, "4": 2, "5": 2, "6": 2}).astype(int)
o = pd.read_csv(os.environ.get("BCMID_RES",WORK + "/res") + "/fm/oof_late_fm_mg+us_concat_nouman.csv", dtype={"case_id": str}).groupby("case_id")[["p0", "p1", "p2"]].mean()
c = c.join(o)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
bins = [(2006, 2014), (2015, 2017), (2018, 2020), (2021, 2023)]
labs, n, frac = [], [], []
for lo, hi in bins:
    s = c[(c.year >= lo) & (c.year <= hi)]; labs.append(f"{lo}–\n{hi}"); n.append(len(s)); frac.append((s.y == 2).mean())
x = np.arange(len(bins))
ax[0].bar(x, frac, width=0.6, color=[GREY, GREY, GREY, ORANGE], edgecolor="white", linewidth=2)
for xx, f, nn in zip(x, frac, n): ax[0].text(xx, f + 0.02, f"{f:.0%}\n(n={nn})", ha="center", fontsize=7.5, color=INK)
ax[0].set_xticks(x); ax[0].set_xticklabels(labs); ax[0].set_ylim(0, 0.8); ax[0].set_ylabel("Fraction positive (BI-RADS 4–6)")
ax[0].set_title("(a) Positive prevalence by acquisition year", fontsize=8.5); ax[0].yaxis.grid(True, color=GRID); ax[0].set_axisbelow(True)
macro = lambda s: np.mean([roc_auc_score(s.y == k, s[f"p{k}"]) for k in range(3)])
items = [("All cases", c), ("Scanner A only", c[c.scB == 0]), ("≤ 2020 only", c[c.year <= 2020]), ("Scanner A, ≤ 2020", c[(c.scB == 0) & (c.year <= 2020)])]
vals = [(l, macro(s), len(s)) for l, s in items]
yy = np.arange(len(vals))[::-1]
for (l, v, nn), y_ in zip(vals, yy):
    ax[1].plot(v, y_, "o", ms=9, color=BLUE, mec="white", mew=1.5); ax[1].text(v + 0.012, y_, f"{v:.3f} (n={nn})", va="center", fontsize=7.5, color=INK)
ax[1].axvline(0.643, color=ORANGE, ls="--", lw=1.5); ax[1].text(0.646, -0.75, "year-only model 0.643", fontsize=7, color=INK2)
ax[1].set_yticks(yy); ax[1].set_yticklabels([l for l, _, _ in vals]); ax[1].set_xlim(0.6, 0.95); ax[1].set_ylim(-1, len(vals) - 0.4)
ax[1].set_xlabel("Macro AUROC, FM fusion"); ax[1].set_title("(b) Performance within homogeneous subsets", fontsize=8.5)
ax[1].xaxis.grid(True, color=GRID); ax[1].set_axisbelow(True)
fig.tight_layout(); save(fig, "fig8_confounder")
print("ok")
