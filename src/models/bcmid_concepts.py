"""Concept-bottleneck features from BI-RADS lexicon prompts + evaluation (internal CV, external KAU / BUS-BRA)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import sys, os, re, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
POOL = os.environ.get("MC_POOL", "cls"); TXT = os.environ.get("TXT", WORK + "/txt")
P = json.load(open(f"{TXT}/prompts.json")); pj = np.load(f"{TXT}/mc_proj.npz"); mt = np.load(f"{TXT}/mc_text.npz"); st = np.load(f"{TXT}/sig_text.npz")
Wi, bi = pj["image_projection__projection__weight"], pj["image_projection__projection__bias"]
Wt, bt = pj["text_projection__projection__weight"], pj["text_projection__projection__bias"]
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
TEXT = {"mg": nrm(mt[POOL] @ Wt.T + bt), "us": nrm(st["emb"])}
CONC = {m: list(dict.fromkeys(p["concept"] for p in P[m])) for m in ("mg", "us")}

def concept_scores(I, m):
    """I: images x raw dim -> images x n_concepts (mean_pos - mean_neg cosine)."""
    I = nrm(I @ Wi.T + bi) if m == "mg" else nrm(I)
    S = I @ TEXT[m].T; out = []
    for c in CONC[m]:
        pos = [i for i, p in enumerate(P[m]) if p["concept"] == c and p["pol"] == 1]
        neg = [i for i, p in enumerate(P[m]) if p["concept"] == c and p["pol"] == 0]
        out.append(S[:, pos].mean(1) - S[:, neg].mean(1))
    return np.stack(out, 1)

def agg(keys, X):
    df = pd.DataFrame(X); df["k"] = keys; g = df.groupby("k")
    return pd.DataFrame(np.concatenate([g.mean().values, g.max().values], 1), index=g.mean().index)

# ---- BCMID
cases = pd.read_csv(WORK + "/tok/cases.csv", dtype=str); cases["y"] = cases.birads.astype(int).map({1: 0, 2: 0, 0: 1, 3: 1, 4: 2, 5: 2, 6: 2})
F, R = {}, {}
for m in ("mg", "us"):
    z = np.load(f"{WORK}/tok/tok_fm_{m}.npz")
    F[m] = agg(z["case_ids"], concept_scores(z["emb"], m)).loc[cases.case_id].values
    e = np.load(f"{WORK}/tok/emb_fm_{m}.npz"); R[m] = pd.DataFrame(e["emb"], index=e["ids"]).loc[cases.case_id].values
y = cases.y.values

sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]
import importlib.util
spec = importlib.util.spec_from_file_location("bb", SRC("models/bcmid_baseline.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
cs = bb.load_cases().set_index("case_id").loc[cases.case_id].reset_index()
def macro(y, P): return float(np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)]))
def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))

def cv(X, C, seeds=(0, 1, 2)):
    Ps = []
    for s in seeds:
        P = np.zeros((len(y), 3)); idx = {c: i for i, c in enumerate(cs.case_id)}
        for fold, tri, vai, tec in bb.splits(bb.load_cases(), s):
            tr = [idx[c] for c in pd.concat([tri, vai]).case_id]; te = [idx[c] for c in tec.case_id]
            P[te] = lr(C).fit(X[tr], y[tr]).predict_proba(X[te])
        Ps.append(P)
    return np.mean(Ps, 0)
res = {}
feats = {"concept_MG": F["mg"], "concept_US": F["us"], "concept_MG+US": np.hstack([F["mg"], F["us"]]),
         "emb_MG": R["mg"], "emb_US": R["us"], "emb_MG+US": np.hstack([R["mg"], R["us"]]),
         "emb+concept": np.hstack([R["mg"], R["us"], F["mg"], F["us"]])}
for name, X in feats.items():
    Cs = [0.01, 0.1, 1.0] if name.startswith("concept") else [0.0005, 0.002, 0.01]
    r = {C: macro(y, cv(X, C)) for C in Cs}
    res[name] = r; print(f"{name:16s} dim {X.shape[1]:5d}  " + "  ".join(f"C={C}: {v:.3f}" for C, v in r.items()), flush=True)
json.dump({k: {str(c): v for c, v in d.items()} for k, d in res.items()}, open(f"{WORK}/res3/concepts_internal_{POOL}.json", "w"), indent=1)
