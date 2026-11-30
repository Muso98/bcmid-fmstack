import os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gradcam_render import prep
plt.rcParams.update({"font.family": "DejaVu Sans"})
INK, INK2 = "#1f2328", "#5b6270"
C = dict(mg="#C8632B", mgl="#FCEBDF", us="#2F6DB5", usl="#E4EEFA", fu="#23865B", ful="#E3F3EA", gr="#F4F5F7")
fig = plt.figure(figsize=(12.5, 7.25)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 125); ax.set_ylim(0, 72.5); ax.axis("off")
def rbox(x, y, w, h, fc="white", ec=INK2, lw=1.0, ls="-", r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def T(x, y, s, fs=8, c=INK, w="normal", ha="center", va="center", st="normal", z=5): ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, style=st, zorder=z)
def arr(x1, y1, x2, y2, c=INK2, lw=1.2, ls="-", cs="arc3"): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.5", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=cs), zorder=4)
def img(g, x, y, w, h, ec):
    ax.imshow(g, cmap="gray", extent=[x, x + w, y, y + h], aspect="auto", zorder=3); ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=1.2, zorder=3.5))
def vec(x, y, n, h, col, w=1.0, seed=0):
    r = np.random.default_rng(seed).uniform(0.25, 1, n)
    for i, v in enumerate(r): ax.add_patch(Rectangle((x, y + i * h / n), w, h / n, fc=col, alpha=v, ec="white", lw=0.3, zorder=3))
def probs(x, y, p, cols, w=6, h=7, lab=None):
    for i, (v, c) in enumerate(zip(p, cols)):
        ax.add_patch(Rectangle((x + i * w / 3 + 0.25, y), w / 3 - 0.5, h * v, fc=c, ec="none", zorder=3))
    ax.plot([x, x + w], [y, y], color=INK2, lw=0.8, zorder=3)
    for i, l in enumerate(["R", "I", "P"]): T(x + (i + 0.5) * w / 3, y - 1.1, l, fs=6.5, c=INK2)
    if lab: T(x + w / 2, y + h + 1.4, lab, fs=7.5, c=INK)
def enc(x, y, w, h, fc, ec, t1, t2, d):
    ax.add_patch(Polygon([(x, y), (x + w, y + h * 0.22), (x + w, y + h * 0.78), (x, y + h)], closed=True, fc=fc, ec=ec, lw=1.3, zorder=2))
    T(x + w * 0.47, y + h * 0.62, t1, fs=8.6, w="bold"); T(x + w * 0.47, y + h * 0.44, t2, fs=7.2, c=INK2)
    T(x + w * 0.47, y + h * 0.25, "frozen (no fine-tuning)", fs=6.6, c=ec, st="italic"); T(x + w + 1.6, y + h / 2 + 3.2, d, fs=7, c=INK2, ha="left")
CL = ["#8a8f98", "#c9a227", "#b23a3a"]
T(1.5, 71, "(a) FM-Stack architecture", fs=10.5, w="bold", ha="left")
rows = [("mg", 46, "Mammography", "CC + MLO, 1–4 images / case", ["L_CC_1", "L_MLO_1"], "Polarity check · Otsu breast crop\nflip R→L · resize 1520 × 912",
         "Mammo-CLIP", "EfficientNet-B5", "2048-d / image", "4096", "p$_{MG}$", [0.023, 0.166, 0.811]),
        ("us", 15, "Ultrasound", "B-mode, 1–16 frames / case", ["US_L_1", "US_L_2"], "Zero-pad to square\nresize 448 × 448",
         "MedSigLIP-448", "SigLIP-400M ViT", "1152-d / image", "2304", "p$_{US}$", [0.037, 0.115, 0.848])]
for key, y0, name, sub, views, pre, e1, e2, dim, cd, pl, pp in rows:
    col, lc = C[key], C[key + "l"]
    rbox(1, y0 - 2.5, 121.5 - 33, 25, fc=lc, ec="none", r=2, z=0)
    T(2.5, y0 + 20.8, name, fs=9.5, w="bold", c=col, ha="left"); T(2.5 + len(name) * 1.55, y0 + 20.8, sub, fs=7.2, c=INK2, ha="left")
    for k, v in enumerate(views):
        g, _ = prep("2829y16", v); hh = 13.5; ww = hh * g.shape[1] / g.shape[0] * (7.6 / 12.5) * (125 / 76) if key == "mg" else 11.5
        ww = min(ww, 11.5); img(g, 3 + k * 3.2, y0 + 1.5 - k * 1.6 + 1.6, ww, hh, col)
    arr(18.5, y0 + 9, 21.5, y0 + 9)
    rbox(21.8, y0 + 3.5, 16, 11, fc="white", ec=col); T(29.8, y0 + 11.8, "Preprocessing", fs=7.8, w="bold"); T(29.8, y0 + 7.4, pre, fs=6.6, c=INK2)
    arr(38, y0 + 9, 40.6, y0 + 9)
    enc(41, y0 + 0.5, 15, 17, "white", col, e1, e2, "")
    T(48.5, y0 - 1.0, dim, fs=6.8, c=INK2)
    arr(56.3, y0 + 9, 59, y0 + 9)
    for k in range(3): vec(59.3 + k * 1.5, y0 + 3.5, 10, 11, col, w=1.1, seed=k + (0 if key == "mg" else 9))
    T(61.6, y0 + 1.6, "per image", fs=6.4, c=INK2)
    arr(64, y0 + 9, 67.6, y0 + 9); T(65.8, y0 + 19.0, "mean ‖ max\npooling", fs=6.4, c=INK2); arr(65.8, y0 + 17.2, 65.8, y0 + 10.2, c="#b0b4bb", lw=0.7)
    vec(67.9, y0 + 1.5, 16, 15, col, w=1.5, seed=3 + (0 if key == "mg" else 5)); T(68.65, y0 - 0.2, cd + "-d", fs=6.6, c=INK2)
    arr(69.8, y0 + 9, 72.4, y0 + 9)
    rbox(72.7, y0 + 4.5, 7.6, 9, fc="white", ec=col); T(76.5, y0 + 10.6, "Logistic", fs=7.2, w="bold"); T(76.5, y0 + 7.8, "regression", fs=7.2, w="bold"); T(76.5, y0 + 5.6, "class-balanced", fs=5.8, c=INK2)
    arr(80.5, y0 + 9, 82.3, y0 + 9)
    probs(82.6, y0 + 5, pp, CL, w=6.6, h=9, lab=pl)
# fusion block
rbox(92.5, 12.5, 31, 56.5, fc=C["ful"], ec="none", r=2, z=0)
T(94, 66.5, "Class-wise late fusion", fs=9.5, w="bold", c=C["fu"], ha="left")
arr(89.6, 55, 97.8, 44.8, c=C["mg"], cs="arc3,rad=-0.15"); arr(89.6, 24, 97.8, 33.2, c=C["us"], cs="arc3,rad=0.15")
T(93.6, 51.5, "log p$_{MG}$", fs=7, c=C["mg"]); T(93.6, 27.0, "log p$_{US}$", fs=7, c=C["us"])
rbox(98, 30, 15, 18, fc="white", ec=C["fu"], lw=1.3)
T(105.5, 45.6, "Meta-learner (LR)", fs=7.8, w="bold")
Wm = np.array([[1.2, -.3, -.6, .9, -.2, -.7], [-.4, .5, -.1, -.5, 1.1, -.4], [-.7, -.2, 1.3, -.6, -.3, .8]])
for i in range(3):
    for j in range(6):
        v = Wm[i, j]; ax.add_patch(Rectangle((99.6 + j * 1.95, 40.2 - i * 2.3), 1.85, 2.2, fc=plt.cm.RdBu_r(0.5 + v / 3), ec="white", lw=0.4, zorder=3))
ax.plot([99.6 + 3 * 1.95] * 2, [35.6, 42.4], color=INK, lw=0.8, zorder=4)
T(102.5, 43.3, "MG", fs=6, c=C["mg"]); T(108.4, 43.3, "US", fs=6, c=C["us"])
for i, l in enumerate(["R", "I", "P"]): T(99.0, 41.3 - i * 2.3, l, fs=6, c=INK2)
T(105.5, 33.8, "W ∈ ℝ$^{3×6}$: per-class", fs=6.4, c=INK2); T(105.5, 31.7, "modality weights + softmax", fs=6.4, c=INK2)
arr(113.3, 39, 115.6, 39)
probs(115.8, 34, [0.008, 0.032, 0.960], CL, w=6.6, h=9.5, lab="Output")
for i, (l, c) in enumerate(zip(["Routine (BI-RADS 1–2)", "Indeterminate (0, 3)", "Positive (4–6)"], CL)):
    ax.add_patch(Rectangle((99, 25.3 - i * 2.6), 1.6, 1.6, fc=c, ec="none")); T(101.3, 26.1 - i * 2.6, l, fs=6.8, ha="left")
rbox(94, 14, 28, 5.5, fc="white", ec=C["fu"], ls=(0, (3, 2)), lw=0.9)
T(108, 16.75, "Missing modality → remaining base model used alone", fs=6.4, c=INK2)
T(108, 56.5, "Example: case 2829y16, BI-RADS 5", fs=6.6, c=INK2, st="italic"); T(108, 54.3, "p(positive): MG 0.81 · US 0.85 · fused 0.96", fs=6.6, c=INK2, st="italic")
# panel b: nested training
T(1.5, 9.4, "(b) Nested training (per outer fold, patient-grouped)", fs=10.5, w="bold", ha="left")
x = 2; y = 2.2
for k in range(5):
    fc = "#d0d4da" if k == 4 else "white"; rbox(x + k * 5.6, y, 5.2, 4, fc=fc, ec=INK2, r=0.6); T(x + k * 5.6 + 2.6, y + 2, "test" if k == 4 else f"train", fs=6.2, c=INK2)
T(16, 7.4, "Outer 5-fold CV × 3 seeds", fs=7, c=INK2)
arr(31, 4.2, 35.5, 4.2)
for k in range(5): rbox(36 + k * 4.4, y, 4.0, 4, fc="white", ec=C["fu"], r=0.6); T(38 + k * 4.4, y + 2, str(k + 1), fs=6.4, c=INK2)
T(46.8, 7.4, "Inner 5-fold on training patients", fs=7, c=INK2); T(46.8, 0.6, "out-of-fold p$_{MG}$, p$_{US}$", fs=6.4, c=INK2)
arr(58.3, 4.2, 62.5, 4.2)
rbox(63, y, 17, 4, fc=C["ful"], ec=C["fu"], r=0.6); T(71.5, y + 2, "fit meta-learner", fs=6.8)
arr(80.3, 4.2, 84.5, 4.2)
rbox(85, y, 37, 4, fc="#d0d4da", ec=INK2, r=0.6); T(103.5, y + 2, "predict held-out test patients → pooled out-of-fold AUROC", fs=6.8)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "figures", "fig1_pipeline.png"), dpi=300)
