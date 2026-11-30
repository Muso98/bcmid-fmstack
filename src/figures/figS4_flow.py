import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
exec(open(SRC("figures/bcmid_figures_v3.py")).read().split("P = {k:")[0])
fig, ax = plt.subplots(figsize=(9.5, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, t, fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec=INK2, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6)
def arr(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
box(2, 37, 30, 10, "BCMID v3\n332 cases · 323 women\n951 MG + 1050 US images", "#e9f1fb")
box(2, 21, 30, 10, "Excluded: 1 US image (0 bytes)\nAnalysed: 332 cases\n951 MG + 1049 US images")
box(2, 2, 30, 13, "3 classes\nroutine BI-RADS 1–2: 217\nindeterminate 0, 3: 52\npositive 4–6: 63")
arr(17, 37, 17, 31.6); arr(17, 21, 17, 15.6)
box(36, 21, 31, 26, "Internal validation\npatient-grouped 5-fold CV × 3 seeds\n\nper outer fold:\ntrain 211–213 · inner val 53–54 · test 66–67\n\nevery case tested once per seed\n(pooled out-of-fold)", "#eef8f3")
arr(32.6, 26, 36, 30)
box(71, 31, 27, 16, "KAU-BCMD (MG only)\n2378 images → 512 women\nroutine 374 · indet. 97 · positive 41", "#fdeee7")
box(71, 9, 27, 16, "BUS-BRA (US only)\n1875 images → 1064 cases\nroutine 304 · indet. 279 · positive 481\n(342 biopsy-proven malignant)", "#fdeee7")
arr(67.6, 38, 71, 39); arr(67.6, 28, 71, 17)
ax.text(68, 48.5, "External, per modality (branch trained on all BCMID)", fontsize=7.6, color=INK2, ha="center")
save(fig, "figS4_flow")
