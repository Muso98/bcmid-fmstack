import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import numpy as np, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, pandas as pd
exec(open(SRC("figures/bcmid_figures_v3.py")).read().split("P = {k:")[0])
D = WORK + "/samples_err/"
def mg(f):
    g = cv2.imread(D + f, 0).astype(np.float32) / 255; h = np.histogram(g, 32, (0, 1))[0]
    if h.argmax() > 16: g = 1 - g
    return g
def us(f): return cv2.imread(D + f, 0)
o = pd.read_csv(WORK + "/final/stack2.csv", dtype={"case_id": str}).set_index("case_id")
cases = [("1291y17", ["1291y17_R_CC_1_s.png", "1291y17_R_MLO_1_s.png"], "1291y17_US_R_1.png", "Positive (BI-RADS 6)",
          "Known left-breast cancer after chemoradiation; only right-breast\nimages are in the dataset, and they are normal."),
         ("2645y10", ["2645y10_L_CC_1_s.png", "2645y10_L_MLO_2_s.png"], "2645y10_US_L_1.png", "Routine (BI-RADS 2)",
          "Follow-up after right mastectomy; calcified fibroadenoma and axillary\nnodes with focal cortical thickening, judged benign/reactive."),
         ("1349y17", ["1349y17_R_CC_1_s.png", "1349y17_R_MLO_1_s.png"], "1349y17_US_R_1.png", "Indeterminate (BI-RADS 3)",
          "Focal asymmetry in dense breast; US shows glandular tissue only;\n6-month follow-up recommended.")]
names = ["routine", "indeterminate", "positive"]
fig, axs = plt.subplots(3, 4, figsize=(10, 8.2), gridspec_kw=dict(width_ratios=[1, 1, 1.5, 1.9]))
for r, (cid, mgs, u, truth, note) in enumerate(cases):
    for j, f in enumerate(mgs): axs[r, j].imshow(mg(f), cmap="gray"); axs[r, j].set_title(f.split("_")[1] + " " + f.split("_")[2], fontsize=8)
    axs[r, 2].imshow(us(u), cmap="gray"); axs[r, 2].set_title("US", fontsize=8)
    p = o.loc[cid, ["p0", "p1", "p2"]].values.astype(float)
    t = f"Case {cid}\nTrue: {truth}\nFM-Stack: {names[p.argmax()]} ({p.max():.2f})\n" + "\n".join(f"  p({n}) = {v:.2f}" for n, v in zip(names, p)) + "\n\nReport: " + note
    axs[r, 3].text(0, 0.5, t, fontsize=7.6, va="center", color=INK)
    for a in axs[r]: a.axis("off")
plt.tight_layout(); save(fig, "figS3_errors")
