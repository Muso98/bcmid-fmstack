"""Core for the revision analyses: per-image frozen tokens -> case features -> full nested protocol
(patient-grouped outer 5-fold x 3 seeds, inner validation split for C, inner 5-fold OOF for the meta-learner)."""
from _paths import ROOT, WORK, KAGGLE, OUT

import warnings; warnings.filterwarnings("ignore")
import re, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
SPL = ROOT + "/splits"
lab = pd.read_csv(f"{SPL}/cases_patients_labels.csv", dtype={"case_id": str})
cases_csv = pd.read_csv(WORK + "/tok/cases.csv", dtype={"case_id": str, "birads": str})
CID = cases_csv.case_id.tolist()                      # canonical order used by every cache / OOF file
lab = lab.set_index("case_id").loc[CID]
Y = lab.label_3class.values.astype(int); BIRADS = lab.birads.values.astype(int)
GRP = np.array([str(int(re.match(r"^(\d+)y", c).group(1))) for c in CID])
META = pd.read_csv(f"{SPL}/case_meta.csv", dtype={"case_id": str}).set_index("case_id").loc[CID]
CNT = pd.read_csv(f"{SPL}/case_image_counts.csv", dtype={"case_id": str}).set_index("case_id").loc[CID]

def tok(f):
    z = np.load(f); return np.array([str(c) for c in z["case_ids"]]), np.array([str(x) for x in z["files"]]), z["emb"]
def pool(ids, E, how="meanmax", select=None):
    """ids: per-image case ids; E: per-image embeddings. select(case_id, idx_array) -> subset of idx."""
    out = []; d = {}
    for i, c in enumerate(ids): d.setdefault(c, []).append(i)
    dim = E.shape[1] * (2 if how == "meanmax" else 1)
    for c in CID:
        ix = np.array(d.get(c, []), int)
        if select is not None and len(ix): ix = select(c, ix)
        if len(ix) == 0: out.append(np.zeros(dim, np.float32)); continue
        e = E[ix]; out.append(np.concatenate([e.mean(0), e.max(0)]) if how == "meanmax" else e.mean(0))
    return np.stack(out).astype(np.float32)

def macro(y, P, classes=(0, 1, 2)):
    try: return float(np.mean([roc_auc_score(y == k, P[:, k]) for k in classes]))
    except ValueError: return np.nan
def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
CS_BIG, CS_SMALL = [0.0003, 0.001, 0.003, 0.01], [0.001, 0.003, 0.01, 0.03]

def make_splits(mask, seed, y):
    """identical logic to bcmid_baseline.splits, restricted to cases in mask; returns index arrays into the full cohort"""
    idx = np.where(mask)[0]
    sg = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    out = []
    for f, (tr, te) in enumerate(sg.split(idx, y[idx], GRP[idx])):
        tri, tei = idx[tr], idx[te]
        inner = StratifiedGroupKFold(max(2, min(5, int(np.bincount(y[tri], minlength=3).min()))), shuffle=True, random_state=seed)
        a, v = next(inner.split(tri, y[tri], GRP[tri]))
        out.append((f, tri[a], tri[v], tei))
    return out

def base_folds(X, mask, y, seeds=(0, 1, 2), CS=None):
    """per seed/fold: inner-validation choice of C, inner 5-fold OOF on the training patients (for stacking), test probs"""
    CS = CS or (CS_BIG if X.shape[1] > 1500 else CS_SMALL)
    res = {}
    for s in seeds:
        for f, a, v, te in make_splits(mask, s, y):
            sc = {C: macro(y[v], lr(C).fit(X[a], y[a]).predict_proba(X[v])) for C in CS}; C = max(sc, key=lambda k: (np.nan_to_num(sc[k], nan=-1)))
            tr = np.concatenate([a, v]); Z = np.zeros((len(tr), 3))
            for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(tr, y[tr], GRP[tr]):
                Z[j] = lr(C).fit(X[tr[i]], y[tr[i]]).predict_proba(X[tr[j]])
            res[(s, f)] = dict(tr=tr, te=te, Z=Z, Zt=lr(C).fit(X[tr], y[tr]).predict_proba(X[te]), C=C, CS=CS)
    return res

def oof(folds, n, seeds=(0, 1, 2), key="Zt"):
    Ps = []
    for s in seeds:
        P = np.full((n, 3), np.nan)
        for (s_, f), d in folds.items():
            if s_ == s: P[d["te"]] = d[key]
        Ps.append(P)
    return np.nanmean(Ps, 0), Ps

def stack(fold_list, y, seeds=(0, 1, 2), C=1.0, transform="log", return_models=False):
    Ps, models = [], {}
    n = len(y)
    for s in seeds:
        P = np.full((n, 3), np.nan)
        for key in [k for k in fold_list[0] if k[0] == s]:
            d = [fl[key] for fl in fold_list]; tr, te = d[0]["tr"], d[0]["te"]
            Z = np.hstack([x["Z"] for x in d]); Zt = np.hstack([x["Zt"] for x in d])
            Z, Zt = tf(Z, transform), tf(Zt, transform)
            m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(Z, y[tr])
            P[te] = m.predict_proba(Zt); models[key] = m
        Ps.append(P)
    return (np.nanmean(Ps, 0), Ps, models) if return_models else (np.nanmean(Ps, 0), Ps)

def tf(Z, how):
    L = np.log(Z + 1e-6)
    if how == "log": return L
    if how == "clr":     # centred log-ratio per model block (removes the softmax redundancy)
        B = L.reshape(len(L), -1, 3); return (B - B.mean(2, keepdims=True)).reshape(len(L), -1)
    if how == "logodds2":  # two log-odds per model: log(p1/p0), log(p2/p0)
        B = L.reshape(len(L), -1, 3); return np.concatenate([B[..., 1] - B[..., 0], B[..., 2] - B[..., 0]], 1)
    raise ValueError(how)

def early(XA, XB, mask, y, seeds=(0, 1, 2)):
    return base_folds(np.hstack([XA, XB]), mask, y, seeds, CS_BIG)

# bootstrap helpers (patient clusters)
def boots(mask=None, B=2000, seed=0):
    idx = np.arange(len(Y)) if mask is None else np.where(mask)[0]
    g = GRP[idx]; ug = np.unique(g); gi = {u: idx[g == u] for u in ug}; r = np.random.default_rng(seed)
    return [np.concatenate([gi[u] for u in r.choice(ug, len(ug))]) for _ in range(B)]
def ci(fn, BS):
    v = [fn(ix) for ix in BS]; v = [x for x in v if x == x]; return np.percentile(v, [2.5, 97.5])
def paired(fa, fb, BS):
    d = np.array([fa(ix) - fb(ix) for ix in BS]); d = d[d == d]
    p = max(1 / len(d), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return np.percentile(d, [2.5, 97.5]), p, d.std()
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.zeros(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
