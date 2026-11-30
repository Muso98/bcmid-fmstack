import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
exec(open(SRC("figures/bcmid_figures_v3.py")).read().split("P = {k:")[0])
fig, ax = plt.subplots(figsize=(10, 3.7)); ax.set_xlim(0, 100.5); ax.set_ylim(0, 40); ax.axis("off")
def box(x, y, w, h, t, fc="#ffffff", ec=INK2, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")
def arr(x1, y1, x2, y2, c=INK2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0))
LB, LO = "#e9f1fb", "#fdeee7"
for yy, lab, prep, enc, agg, lr, col in ((26, "Mammography\n1–4 images\n(CC, MLO)", "Polarity fix, Otsu\nbreast crop, flip R→L\n1520 × 912", "Mammo-CLIP\nEfficientNet-B5\n(frozen) → 2048", "[mean ‖ max]\n4096", "Logistic\nregression\n→ p_MG (3)", LO),
                                          (5, "Ultrasound\n1–16 images", "Zero-pad to square\n448 × 448", "MedSigLIP-448\n(frozen) → 1152", "[mean ‖ max]\n2304", "Logistic\nregression\n→ p_US (3)", LB)):
    box(1, yy, 11, 10, lab, fc=col); box(16, yy, 15, 10, prep); box(35, yy, 15, 10, enc, fc=col, bold=True); box(54, yy, 10, 10, agg); box(68, yy, 11, 10, lr)
    for a, b in ((12, 16), (31, 35), (50, 54), (64, 68)): arr(a + 0.3, yy + 5, b - 0.3, yy + 5)
box(83, 13, 16.5, 15, "Meta-learner (LR)\ninputs: log p_MG, log p_US\nweights W: 3 × 6\n\nRoutine | Indeterminate\n| Positive", fc="#eef8f3", fs=6.9)
arr(79.3, 31, 83, 24); arr(79.3, 10, 83, 17)
ax.text(73.5, 19.3, "class-wise\nlate fusion", ha="center", va="center", fontsize=7.2, color=INK2, style="italic")
ax.text(50, 0.6, "Nested training: base models' inner 5-fold out-of-fold probabilities train the meta-learner inside every outer fold; one modality missing → its partner's base model is used alone.",
        ha="center", fontsize=7.4, color=INK2)
save(fig, "fig1_pipeline")
