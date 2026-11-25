import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import cv2, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open(SRC("figures/bcmid_figures_v3.py")).read().split("P = {k:")[0])
G = WORK + "/gc/gradcam/"
rows = [("2829y16", ["L_CC_1", "L_MLO_1", "US_L_1"], "BI-RADS 5 · FM-Stack p(positive) = 0.96\nMG 0.81 · US 0.85",
         "Report: de novo left upper-outer\nspiculated mass (US 35 × 17 mm).\nMaps fall on the mass in both views\nand on the US lesion."),
        ("1019y18", ["L_CC_1", "L_MLO_2", "US_L_1"], "BI-RADS 5 · FM-Stack p(positive) = 0.99\nMG 0.90 · US 0.85",
         "Report: left upper-outer spiculated\nlesion with distortion (US 27 mm).\nMLO map partly on the upper-outer\nregion; CC map also on a skin marker."),
        ("1893y11", ["R_CC_1", "R_MLO_1", "US_R_1"], "BI-RADS 4 · FM-Stack p(positive) = 0.99\nMG 0.96 · US 0.64",
         "MG maps concentrate on a radio-\nopaque linear (scar) skin marker,\nnot on parenchyma: a possible\nshortcut. US map is weak.")]
fig, axs = plt.subplots(3, 4, figsize=(10.5, 8.6), gridspec_kw=dict(width_ratios=[1, 1, 1.45, 1.35]))
for r, (c, fs, prob, note) in enumerate(rows):
    for j, f in enumerate(fs):
        im = cv2.cvtColor(cv2.imread(f"{G}{c}_{c}_{f}.png"), cv2.COLOR_BGR2RGB)
        axs[r, j].imshow(im); axs[r, j].set_title(f.replace("_1", "").replace("_2", "").replace("_", " "), fontsize=8.5); axs[r, j].axis("off")
    axs[r, 3].axis("off"); axs[r, 3].text(0, 0.62, f"Case {c}\n{prob}", fontsize=8.2, va="center", weight="bold", color=INK)
    axs[r, 3].text(0, 0.22, note, fontsize=7.8, va="center", color=INK2)
plt.tight_layout(); save(fig, "fig8_gradcam")
