import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import sys, re, pickle, numpy as np, pandas as pd
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]
import importlib.util
spec = importlib.util.spec_from_file_location("bb", SRC("models/bcmid_baseline.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
cases = bb.load_cases(); cid = cases.case_id.tolist(); y = cases.y.values; grp = np.array([bb.patient_group(c) for c in cid])
def agg(keys, E, index=None):
    df = pd.DataFrame(E); df["k"] = keys; g = df.groupby("k"); A = pd.DataFrame(np.concatenate([g.mean().values, g.max().values], 1), index=g.mean().index)
    return A.reindex(index) if index is not None else A
z = np.load(WORK + "/tok/tok_fm_mg.npz"); Xmc = agg([str(c) for c in z["case_ids"]], z["emb"], cid).values
z = np.load(WORK + "/ext5/tok_dino_mg.npz"); Xdi = agg([str(c) for c in z["case_ids"]], z["emb"], cid).values
pid = lambda i: re.match(r"^\d+_(BC\d+)", i.split("|")[1].replace(" ", "")).group(1)
lm = {"BIRAD1": 0, "Birad3": 1, "Birad4": 2, "Birad5": 2}
z1 = np.load(WORK + "/ext/ext_kau_mg.npz"); z2 = {"ids": np.load(WORK + "/kd/ids.npy", allow_pickle=True), "emb": np.load(WORK + "/kd/emb.npy")}
K1 = agg([pid(i) for i in z1["ids"]], z1["emb"]); K2 = agg([pid(i) for i in z2["ids"]], z2["emb"]).reindex(K1.index)
ky = pd.Series({pid(i): lm[i.split("|")[0]] for i in z1["ids"]}).loc[K1.index].values
print("KAU patients", len(ky), np.bincount(ky))
Cmode = lambda n: Counter(v["C"] for v in pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb"))["folds"].values()).most_common(1)[0][0]
Cmc, Cdi = Cmode("mc"), Cmode("dino_mg"); print("C", Cmc, Cdi)
lr = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
def align(Xe, Xb): return (Xe - Xe.mean(0)) / (Xe.std(0) + 1e-6) * Xb.std(0) + Xb.mean(0)
def macro(y, P): return np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
def boot(fn, n, B=2000):
    r = np.random.default_rng(0); return np.percentile([fn(r.integers(0, n, n)) for _ in range(B)], [2.5, 97.5])
# meta-learner for MG-only stack: inner OOF of both bases on all BCMID
Z = np.zeros((len(y), 6))
for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xmc, y, grp):
    Z[j, :3] = lr(Cmc).fit(Xmc[i], y[i]).predict_proba(Xmc[j]); Z[j, 3:] = lr(Cdi).fit(Xdi[i], y[i]).predict_proba(Xdi[j])
meta = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(np.log(Z + 1e-6), y)
bmc, bdi = lr(Cmc).fit(Xmc, y), lr(Cdi).fit(Xdi, y)
rows = []
for al in (False, True):
    A1 = align(K1.values, Xmc) if al else K1.values; A2 = align(K2.values, Xdi) if al else K2.values
    p1, p2 = bmc.predict_proba(A1), bdi.predict_proba(A2); ps = meta.predict_proba(np.log(np.hstack([p1, p2]) + 1e-6))
    for name, P in (("Mammo-CLIP (FM-Stack MG branch)", p1), ("DINOv2-L", p2), ("Mammo-CLIP + DINOv2 stack (FM-Stack+ MG branch)", ps)):
        lo, hi = boot(lambda ix: macro(ky[ix], P[ix]), len(ky)); plo, phi = boot(lambda ix: roc_auc_score(ky[ix] == 2, P[ix, 2]), len(ky))
        rows.append(dict(model=name, align=al, macro=macro(ky, P), lo=lo, hi=hi, auc_routine=roc_auc_score(ky == 0, P[:, 0]),
                         auc_indet=roc_auc_score(ky == 1, P[:, 1]), auc_pos=roc_auc_score(ky == 2, P[:, 2]), pos_lo=plo, pos_hi=phi))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(WORK + "/final/stats/table_external_kau_v3.csv", index=False)
