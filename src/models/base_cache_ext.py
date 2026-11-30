"""Cache base-learner predictions for nested stacking: per seed/outer fold -> inner 5-fold OOF on train, and test-fold probs."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import sys, os, pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
name = sys.argv[1]; W_EXT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]
import importlib.util
spec = importlib.util.spec_from_file_location("bb", SRC("models/bcmid_baseline.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
cases = bb.load_cases(); cid = cases.case_id.tolist(); y = cases.y.values; idx = {c: i for i, c in enumerate(cid)}
grp = np.array([bb.patient_group(c) for c in cid])

def agg(ids, E):
    df = pd.DataFrame(E); df["k"] = [str(i) for i in ids]; g = df.groupby("k")
    return pd.DataFrame(np.concatenate([g.mean().values, g.max().values], 1), index=g.mean().index).reindex(cid).fillna(0).values
def tok(f):
    z = np.load(f); return z["case_ids"], z["files"], z["emb"]
T, E5 = WORK + "/tok", WORK + "/ext5"
if name == "mc":       c, f, e = tok(f"{T}/tok_fm_mg.npz"); X = agg(c, e)
elif name == "mc_tiles":
    c, f, e = tok(f"{E5}/tok_mc_tiles.npz"); X = agg(np.repeat(c, 4), e.reshape(-1, e.shape[-1]))
elif name == "mc_all":  # full image + 4 tiles as tokens
    c1, _, e1 = tok(f"{T}/tok_fm_mg.npz"); c2, _, e2 = tok(f"{E5}/tok_mc_tiles.npz")
    X = agg(np.concatenate([c1, np.repeat(c2, 4)]), np.concatenate([e1, e2.reshape(-1, e2.shape[-1])]))
elif name == "sig":    c, f, e = tok(f"{T}/tok_fm_us.npz"); X = agg(c, e)
elif name == "sig_tta":
    c1, f1, e1 = tok(f"{T}/tok_fm_us.npz"); c2, f2, e2 = tok(f"{E5}/tok_sig_us_flip.npz")
    d2 = dict(zip(f2, e2)); X = agg(c1, np.stack([(a + d2[fn]) / 2 for fn, a in zip(f1, e1)]))
else:                  c, f, e = tok(f"{E5}/tok_{name}.npz"); X = agg(c, e)   # dino_mg, bmc_mg, dino_us, bmc_us
import re
XE, YE = None, None
if W_EXT > 0 and name in ("mc", "sig"):      # add external labelled cases (BI-RADS mapped to the 3 classes) to every training fold
    def agg2(keys, E):
        df = pd.DataFrame(E); df["k"] = keys; g = df.groupby("k")
        return pd.DataFrame(np.concatenate([g.mean().values, g.max().values], 1), index=g.mean().index)
    if name == "mc":
        z = np.load(WORK + "/ext/ext_kau_mg.npz"); pid = [re.match(r"^\d+_(BC\d+)", i.split("|")[1]).group(1) for i in z["ids"]]
        lm = {"BIRAD1": 0, "Birad3": 1, "Birad4": 2, "Birad5": 2}; ly = pd.Series({p: lm[i.split("|")[0]] for p, i in zip(pid, z["ids"])})
        A = agg2(pid, z["emb"]); XE, YE = A.values, ly.loc[A.index].values
    else:
        z = np.load(WORK + "/ext/ext_busbra_us.npz"); meta = pd.read_csv(WORK + "/ext/bus_data.csv").set_index("ID")
        case = [meta.loc[i[:-4], "Case"] for i in z["ids"]]; A = agg2(case, z["emb"])
        XE, YE = A.values, meta.groupby("Case").BIRADS.max().loc[A.index].map({2: 0, 3: 1, 4: 2, 5: 2}).values
    name = f"{name}+ext{W_EXT}"
print(name, X.shape, None if XE is None else XE.shape, flush=True)

CS = [0.0003, 0.001, 0.003, 0.01] if X.shape[1] > 1500 else [0.001, 0.003, 0.01, 0.03]
class LRX:
    """LR fitted on BCMID rows + (optionally) all external rows with weight W_EXT; class-balanced on BCMID counts."""
    def __init__(self, C): self.C = C
    def fit(self, X_, y_):
        cw = len(y_) / (3 * np.bincount(y_, minlength=3)); w = cw[y_]
        if XE is not None:
            X_ = np.vstack([X_, XE]); we = W_EXT * (len(YE) / (3 * np.bincount(YE, minlength=3)))[YE] * len(y_) / len(YE)
            w = np.concatenate([w, we]); y_ = np.concatenate([y_, YE])
        self.s = StandardScaler().fit(X_); self.m = LogisticRegression(C=self.C, max_iter=3000).fit(self.s.transform(X_), y_, sample_weight=w); return self
    def predict_proba(self, X_): return self.m.predict_proba(self.s.transform(X_))
lr = lambda C: LRX(C)
def macro(y, P):
    try: return np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
    except ValueError: return 0
out = {}; Pall = []
for s in (0, 1, 2):
    P = np.zeros((len(y), 3))
    for fold, tri, vai, tec in bb.splits(cases, s):
        a = np.array([idx[c] for c in tri.case_id]); v = np.array([idx[c] for c in vai.case_id]); te = np.array([idx[c] for c in tec.case_id])
        sc = {C: macro(y[v], lr(C).fit(X[a], y[a]).predict_proba(X[v])) for C in CS}; C = max(sc, key=sc.get)
        tr = np.concatenate([a, v]); Z = np.zeros((len(tr), 3))
        for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(tr, y[tr], grp[tr]):
            Z[j] = lr(C).fit(X[tr[i]], y[tr[i]]).predict_proba(X[tr[j]])
        Zt = lr(C).fit(X[tr], y[tr]).predict_proba(X[te]); P[te] = Zt
        out[(s, fold)] = dict(tr=tr, te=te, Z=Z, Zt=Zt, C=C)
    Pall.append(P)
P = np.mean(Pall, 0)
print(name, "unimodal nested macro", round(macro(y, P), 3), [round(roc_auc_score(y == k, P[:, k]), 3) for k in range(3)], flush=True)
pickle.dump(dict(folds=out, P=P, y=y), open(f"{WORK}/cache5/{name}.pkl", "wb"))
