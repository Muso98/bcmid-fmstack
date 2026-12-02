"""Final statistics on the unified OOF set (<work>/final/*.csv): metrics + CI, paired tests (Holm), subgroups, calibration, decision curve."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd, scipy.stats as st
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, recall_score, f1_score
F, OUT = WORK + "/final", WORK + "/final/stats"; import os; os.makedirs(OUT, exist_ok=True)
NAMES = {"cnn_mg": "CNN · MG", "cnn_us": "CNN · US", "cnn_mean": "CNN · MG+US (mean)", "cnn_concat": "CNN · MG+US (concat)",
         "mlp_mg": "FM-MLP · MG", "mlp_us": "FM-MLP · US", "mlp_mean": "FM-MLP · MG+US (mean)", "mlp_concat": "FM-MLP · MG+US (concat)",
         "lr_mc": "FM-LR · MG (Mammo-CLIP)", "lr_dino_mg": "FM-LR · MG (DINOv2)", "lr_sig": "FM-LR · US (MedSigLIP)",
         "lr_concat": "FM-LR · MG+US (early fusion)", "concept": "Concept LR · MG+US (58 BI-RADS scores)",
         "iia": "MDL-IIA-style attention fusion (end-to-end)", "stack2": "FM-Stack · MG+US (proposed)", "stack3": "FM-Stack+ · MG×2+US"}
D = {k: pd.read_csv(f"{F}/{k}.csv", dtype={"case_id": str}) for k in NAMES}
cid = D["stack2"].case_id.values; y = D["stack2"].y.values; P = {k: d[["p0", "p1", "p2"]].values for k, d in D.items()}
groups = np.array([str(int(__import__("re").match(r"^(\d+)y", c).group(1))) for c in cid])   # patient = number before "y"
ug = np.unique(groups); gidx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.default_rng(0); BOOT = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000)]

def macro(y, P): return np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
def metrics(y, P):
    yh = P.argmax(1)
    return dict(macro_auroc=macro(y, P), auc_routine=roc_auc_score(y == 0, P[:, 0]), auc_indet=roc_auc_score(y == 1, P[:, 1]),
                auc_pos=roc_auc_score(y == 2, P[:, 2]), bal_acc=balanced_accuracy_score(y, yh), macro_f1=f1_score(y, yh, average="macro"),
                pos_recall=recall_score(y, yh, labels=[2], average=None)[0])
def ci(fn):
    v = []
    for ix in BOOT:
        try: v.append(fn(ix))
        except ValueError: pass
    return np.percentile(v, [2.5, 97.5])

rows = []
for k in NAMES:
    m = metrics(y, P[k]); lo, hi = ci(lambda ix: macro(y[ix], P[k][ix])); plo, phi = ci(lambda ix: roc_auc_score(y[ix] == 2, P[k][ix, 2]))
    rows.append(dict(key=k, model=NAMES[k], **m, macro_lo=lo, macro_hi=hi, pos_lo=plo, pos_hi=phi))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/table_metrics.csv", index=False)
print(T[["model", "macro_auroc", "macro_lo", "macro_hi", "auc_routine", "auc_indet", "auc_pos", "bal_acc", "macro_f1", "pos_recall"]].round(3).to_string(index=False))

# ---------------- DeLong (positive class)
def delong(y, a, b):
    pos, neg = a[y == 1], a[y == 0]
    def comp(s):
        X, Y = s[y == 1], s[y == 0]
        V = (X[:, None] > Y[None]).astype(float) + 0.5 * (X[:, None] == Y[None])
        return V.mean(), V.mean(1), V.mean(0)
    A, va10, va01 = comp(a); B_, vb10, vb01 = comp(b)
    S10 = np.cov(np.vstack([va10, vb10])); S01 = np.cov(np.vstack([va01, vb01]))
    S = S10 / len(va10) + S01 / len(va01); var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (A - B_) / np.sqrt(var); return 2 * st.norm.sf(abs(z))

# ---------------- paired comparisons (pre-specified family for the proposed model)
fam = [("stack2", "lr_concat", "late stacking vs early fusion (same encoders)"), ("stack2", "mlp_concat", "vs MLP early fusion"),
       ("stack2", "lr_sig", "vs best unimodal (US)"), ("stack2", "lr_mc", "vs MG only"), ("stack2", "cnn_concat", "vs CNN fusion"),
       ("stack2", "concept", "vs concept bottleneck"), ("stack2", "iia", "vs MDL-IIA-style attention fusion"), ("stack3", "stack2", "adding DINOv2 MG encoder")]
pr = []
for a, b, why in fam:
    d = np.array([macro(y[ix], P[a][ix]) - macro(y[ix], P[b][ix]) for ix in BOOT])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())); p = max(p, 1 / len(BOOT))
    pr.append(dict(a=NAMES[a], b=NAMES[b], why=why, delta=macro(y, P[a]) - macro(y, P[b]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=p,
                   delong_pos=delong((y == 2).astype(int), P[a][:, 2], P[b][:, 2])))
C = pd.DataFrame(pr)
for col in ("p", "delong_pos"):                                # Holm within the family
    o = np.argsort(C[col].values); adj = np.zeros(len(C)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(C) - r) * C[col].values[i])); adj[i] = run
    C[col + "_holm"] = adj
C.to_csv(f"{OUT}/table_comparisons.csv", index=False); print(); print(C.round(4).to_string(index=False))

# ---------------- subgroups
meta = pd.read_csv(_os.path.join(ROOT, "splits", "case_meta.csv"), dtype={"case_id": str}).set_index("case_id").loc[cid]
subs = {"All": np.ones(len(y), bool), "Scanner A": meta.scB.values == 0, "Acquired ≤2020": meta.year.values <= 2020,
        "Scanner A & ≤2020": (meta.scB.values == 0) & (meta.year.values <= 2020)}
sg = []
for s, m in subs.items():
    for k in ("stack2", "stack3", "lr_concat", "mlp_concat", "lr_sig", "cnn_concat"):
        sg.append(dict(subset=s, n=int(m.sum()), n_pos=int((y[m] == 2).sum()), model=NAMES[k], macro=macro(y[m], P[k][m]), auc_pos=roc_auc_score(y[m] == 2, P[k][m, 2])))
S = pd.DataFrame(sg); S.to_csv(f"{OUT}/table_subgroups.csv", index=False)
print(); print(S.pivot(index="model", columns="subset", values="macro").round(3).to_string())

# ---------------- missing modality (proposed: base learners)
mm = [dict(model="FM-Stack", both=macro(y, P["stack2"]), mg_only=macro(y, P["lr_mc"]), us_only=macro(y, P["lr_sig"])),
      dict(model="FM-Stack+", both=macro(y, P["stack3"]), mg_only=macro(y, pd.read_csv(f"{F}/stack3_mgonly.csv")[["p0", "p1", "p2"]].values), us_only=macro(y, P["lr_sig"])),
      dict(model="FM-MLP concat (modality dropout 0.2)", both=macro(y, P["mlp_concat"]),
           mg_only=macro(y, pd.read_csv(f"{F}/mlp_concat_noUS.csv")[["p0", "p1", "p2"]].values), us_only=macro(y, pd.read_csv(f"{F}/mlp_concat_noMG.csv")[["p0", "p1", "p2"]].values))]
pd.DataFrame(mm).to_csv(f"{OUT}/table_missing.csv", index=False); print(); print(pd.DataFrame(mm).round(3).to_string(index=False))

# ---------------- calibration (top-label ECE, multiclass Brier) and decision curve (positive class)
def ece(y, P, nb=10):
    conf, pred = P.max(1), P.argmax(1); e = 0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / nb)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e
cal = {k: dict(ece=ece(y, P[k]), brier=float(np.mean(np.sum((P[k] - np.eye(3)[y]) ** 2, 1)))) for k in ("stack2", "stack3", "lr_concat", "mlp_concat", "cnn_concat")}
json.dump(cal, open(f"{OUT}/calibration.json", "w"), indent=1); print(); print(pd.DataFrame(cal).T.round(3))
th = np.linspace(0.02, 0.6, 59); yp = (y == 2).astype(int); prev = yp.mean()
dca = {"threshold": th.tolist(), "treat_all": (prev - (1 - prev) * th / (1 - th)).tolist()}
for k in ("stack2", "stack3", "lr_concat", "cnn_concat"):
    nb = []
    for t in th:
        tp = ((P[k][:, 2] >= t) & (yp == 1)).mean(); fp = ((P[k][:, 2] >= t) & (yp == 0)).mean(); nb.append(tp - fp * t / (1 - t))
    dca[k] = nb
json.dump(dca, open(f"{OUT}/decision_curve.json", "w"))
print("saved to", OUT)
