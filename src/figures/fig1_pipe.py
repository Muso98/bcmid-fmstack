"""Figure 1 (minimal): FM-Stack architecture (a) and nested training (b)."""
import os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gradcam_render import prep
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
INK, INK2 = "#1f2328", "#5b6270"
C = dict(mg="#C8632B", mgl="#FCEBDF", us="#2F6DB5", usl="#E4EEFA", fu="#23865B", ful="#E3F3EA")
CL = ["#8a8f98", "#c9a227", "#b23a3a"]
fig = plt.figure(figsize=(12.5, 6.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 125); ax.set_ylim(0, 66); ax.axis("off")

def rbox(x, y, w, h, fc="white", ec=INK2, lw=1.2, ls="-", r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def T(x, y, s, fs=9, c=INK, w="normal", ha="center", va="center", z=5): ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, zorder=z)
def arr(x1, y1, x2, y2, c=INK2, lw=1.4, cs="arc3"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.55", color=c, lw=lw, shrinkA=0, shrinkB=0, connectionstyle=cs))
def img(g, x, y, w, h, ec):
    ax.imshow(g, cmap="gray", extent=[x, x + w, y, y + h], aspect="auto", zorder=3); ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=1.4, zorder=3.5))
def vec(x, y, n, h, col, w=1.1, seed=0):
    r = np.random.default_rng(seed).uniform(0.25, 1, n)
    for i, v in enumerate(r): ax.add_patch(Rectangle((x, y + i * h / n), w, h / n, fc=col, alpha=v, ec="white", lw=0.4, zorder=3))
def probs(x, y, p, w=6.6, h=9):
    for i, v in enumerate(p): ax.add_patch(Rectangle((x + i * w / 3 + 0.3, y), w / 3 - 0.6, max(h * v, 0.25), fc=CL[i], ec="none", zorder=3))
    ax.plot([x, x + w], [y, y], color=INK2, lw=0.9, zorder=3)
def enc(x, y, w, h, ec, t1, t2):
    ax.add_patch(Polygon([(x, y), (x + w, y + h * 0.22), (x + w, y + h * 0.78), (x, y + h)], closed=True, fc="white", ec=ec, lw=1.6, zorder=2))
    T(x + w * 0.46, y + h * 0.56, t1, fs=10, w="bold"); T(x + w * 0.46, y + h * 0.38, t2, fs=8, c=INK2)
    T(x + 1.6, y + h - 1.8, "❄", fs=12, c=ec, ha="left")

T(1.5, 64.2, "(a)", fs=12, w="bold", ha="left")
rows = [("mg", 40.5, "Mammography", ["L_CC_1", "L_MLO_1"], "Mammo-CLIP", "EfficientNet-B5", [0.023, 0.166, 0.811], "MG"),
        ("us", 13.5, "Ultrasound", ["US_L_1", "US_L_2"], "MedSigLIP", "ViT-448", [0.037, 0.115, 0.848], "US")]
for key, y0, name, views, e1, e2, pp, short in rows:
    col, lc = C[key], C[key + "l"]
    rbox(1, y0 - 2.5, 88.5, 23, fc=lc, ec="none", r=2, z=0)
    T(2.8, y0 + 18.3, name, fs=11, w="bold", c=col, ha="left")
    if key == "mg":
        x = 2.6
        for k, (v, lab) in enumerate(zip(views, ["CC", "MLO"])):
            g, _ = prep("2829y16", v); h = 13.0; w = h * g.shape[1] / g.shape[0]
            if w > 8.0: w = 8.0; h = w * g.shape[0] / g.shape[1]
            img(g, x, y0 + 8 - h / 2 + 0.6, w, h, col); T(x + w / 2, y0 - 0.7, lab, fs=8.5, c=INK2); x += w + 0.7
    else:
        g, _ = prep("2829y16", views[0]); w = 15.0; h = w * g.shape[0] / g.shape[1]
        if h > 15: h = 15; w = h * g.shape[1] / g.shape[0]
        img(g, 2.8, y0 + 8 - h / 2 + 0.3, w, h, col)
    arr(19.8 if key == "mg" else 18.6, y0 + 8, 22.2, y0 + 8)
    rbox(22.5, y0 + 3.5, 13, 9, ec=col); T(29, y0 + 8, "Preprocessing", fs=9.5, w="bold")
    arr(35.8, y0 + 8, 39.2, y0 + 8)
    enc(39.5, y0 - 0.5, 15.5, 17, col, e1, e2)
    arr(55.3, y0 + 8, 58.6, y0 + 8)
    for k in range(3): vec(58.9 + k * 1.6, y0 + 2.5, 10, 11, col, seed=k + (0 if key == "mg" else 9))
    arr(63.9, y0 + 8, 67.6, y0 + 8); T(65.75, y0 + 10.3, "pool", fs=8, c=INK2)
    vec(67.9, y0 + 0.5, 16, 15, col, w=1.6, seed=3 + (0 if key == "mg" else 5))
    arr(69.8, y0 + 8, 72.6, y0 + 8)
    rbox(72.9, y0 + 3.5, 7.4, 9, ec=col); T(76.6, y0 + 8, "LR", fs=10.5, w="bold")
    arr(80.6, y0 + 8, 82.4, y0 + 8)
    probs(82.6, y0 + 3.5, pp); T(85.9, y0 + 14.6, f"p$_{{{short}}}$", fs=10, c=col)
# fusion
rbox(92, 11, 31.5, 52.5, fc=C["ful"], ec="none", r=2, z=0)
T(93.8, 58.8, "Late fusion", fs=11, w="bold", c=C["fu"], ha="left")
arr(89.6, 47, 96.8, 41.5, c=C["mg"], cs="arc3,rad=-0.15"); arr(89.6, 20, 96.8, 29.5, c=C["us"], cs="arc3,rad=0.15")
rbox(97, 26, 15.5, 21, ec=C["fu"], lw=1.6)
T(104.75, 43.6, "Meta-learner", fs=10, w="bold")
Wm = np.array([[1.2, -.3, -.6, .9, -.2, -.7], [-.4, .5, -.1, -.5, 1.1, -.4], [-.7, -.2, 1.3, -.6, -.3, .8]])
x0, y0, cw, ch = 98.9, 37.2, 1.95, 2.5
for i in range(3):
    for j in range(6):
        ax.add_patch(Rectangle((x0 + j * cw, y0 - i * ch), cw - 0.1, ch - 0.1, fc=plt.cm.RdBu_r(0.5 + Wm[i, j] / 3), ec="white", lw=0.4, zorder=3))
ax.plot([x0 + 3 * cw - 0.05] * 2, [y0 - 2 * ch - 0.1, y0 + ch], color=INK, lw=0.9, zorder=4)
for i in range(3): ax.add_patch(Rectangle((x0 - 1.3, y0 - i * ch + 0.45), 0.9, ch - 1.0, fc=CL[i], ec="none", zorder=3))
T(x0 + 1.5 * cw, y0 + ch + 1.2, "MG", fs=8, c=C["mg"], w="bold"); T(x0 + 4.5 * cw, y0 + ch + 1.2, "US", fs=8, c=C["us"], w="bold")
T(104.75, 29.6, "softmax", fs=8.5, c=INK2)
arr(112.8, 36, 115.4, 36)
probs(115.6, 31.5, [0.008, 0.032, 0.960], h=10); T(118.9, 44.2, "Output", fs=10, w="bold")
T(98.4, 9.0 + 0, "", fs=1)
for i, l in enumerate(["Routine", "Indeterminate", "Positive"]):
    ax.add_patch(Rectangle((97.5, 20.6 - i * 3.0), 1.8, 1.8, fc=CL[i], ec="none")); T(100.2, 21.5 - i * 3.0, l, fs=9, ha="left")
T(98.4, 12.5, "❄", fs=12, c=INK2); T(100.2, 12.5, "Frozen encoder", fs=9, ha="left")
# (b) nested training
T(1.5, 8.3, "(b)", fs=12, w="bold", ha="left")
y = 1.5
for k in range(5):
    rbox(7 + k * 5.4, y, 5.0, 4.2, fc="#d0d4da" if k == 4 else "white", ec=INK2, r=0.6); T(9.5 + k * 5.4, y + 2.1, "test" if k == 4 else "train", fs=8, c=INK2)
T(20.5, y + 5.6, "Outer 5-fold CV", fs=8.5, c=INK2)
arr(34.6, y + 2.1, 38.6, y + 2.1)
for k in range(5): rbox(39 + k * 4.4, y, 4.0, 4.2, ec=C["fu"], r=0.6); T(41 + k * 4.4, y + 2.1, str(k + 1), fs=8, c=INK2)
T(49.8, y + 5.6, "Inner 5-fold (training patients)", fs=8.5, c=INK2)
arr(61.3, y + 2.1, 65.3, y + 2.1)
rbox(65.7, y, 18, 4.2, fc=C["ful"], ec=C["fu"], r=0.6); T(74.7, y + 2.1, "Fit meta-learner", fs=8.5)
arr(84, y + 2.1, 88, y + 2.1)
rbox(88.4, y, 35, 4.2, fc="#d0d4da", ec=INK2, r=0.6); T(105.9, y + 2.1, "Predict held-out test patients", fs=8.5)
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "figures", "fig1_pipeline")
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
fig.savefig(out + ".png", dpi=300)
