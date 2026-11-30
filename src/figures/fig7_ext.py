import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open(SRC("figures/bcmid_figures_v3.py")).read().split("P = {k:")[0])
T = pd.read_csv(WORK + "/final/stats/table_metrics.csv").set_index("key")
K = pd.read_csv(WORK + "/final/stats/table_external_kau_v3.csv"); B = pd.read_csv(WORK + "/final/stats/table_external_bus_v3.csv")
k = K[K.model.str.startswith("Mammo-CLIP (")].set_index("align"); b = B.set_index("align")
panels = [("a  Mammography branch → KAU-BCMD (n = 512)", [("Internal, BCMID (out-of-fold)", T.loc["lr_mc", ["macro_auroc", "macro_lo", "macro_hi"]].values, BLUE),
           ("External, no adaptation", k.loc[False, ["macro", "lo", "hi"]].values, ORANGE), ("External, label-free alignment", k.loc[True, ["macro", "lo", "hi"]].values, AQUA)], 0.904),
          ("b  Ultrasound branch → BUS-BRA (n = 1064)", [("Internal, BCMID (out-of-fold)", T.loc["lr_sig", ["macro_auroc", "macro_lo", "macro_hi"]].values, BLUE),
           ("External, no adaptation", b.loc[False, ["macro", "lo", "hi"]].values, ORANGE), ("External, label-free alignment", b.loc[True, ["macro", "lo", "hi"]].values, AQUA)], 0.710)]
fig, axs = plt.subplots(1, 2, figsize=(9.4, 2.9), sharex=True)
for ax, (t, rows, probe) in zip(axs, panels):
    for i, (lab, (m, lo, hi), c) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="round"); ax.plot(m, i, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
        ax.text(hi + 0.008, i, f"{m:.3f}", va="center", fontsize=8.5)
    ax.axvline(probe, color=GREY, ls="--", lw=1); ax.text(probe, 2.45, f"within-dataset\nlinear probe {probe:.2f}", fontsize=7.5, color=INK2, ha="center", va="bottom")
    ax.axvline(0.5, color=GRID, lw=1)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5); ax.set_title(t, loc="left", fontsize=9.5, pad=22)
    ax.set_xlim(0.48, 0.95); ax.set_ylim(-0.5, 2.4); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0); ax.set_xlabel("Macro AUROC (95% CI)")
plt.tight_layout(); save(fig, "fig7_external")
