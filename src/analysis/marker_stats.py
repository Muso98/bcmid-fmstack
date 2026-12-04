"""Marker-masking sensitivity analysis (notebooks/bcmid_markers*.ipynb): FM-Stack and the MG base learner with MG embeddings
re-extracted after inpainting (a) skin-line/background markers only, (b) all bright objects (also removes calcifications).
Needs <BCMID_WORK>/cache5/{mc,sig,mc_skin,mc_masked}.pkl (src/models/base_cache.py). Same bootstrap as bcmid_final_stats.py."""
import os, re, pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); WORK = os.environ.get("BCMID_WORK", os.path.join(ROOT, "work"))
OUT = os.path.join(ROOT, "results", "tables", "markers"); os.makedirs(OUT, exist_ok=True)
B = {n: pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb")) for n in ("mc", "sig", "mc_skin", "mc_masked")}
y = B["mc"]["y"]
cid = pd.read_csv(os.path.join(ROOT, "results", "oof", "stack2.csv"), dtype={"case_id": str}).case_id.values
macro = lambda y, P: np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
def stack(ns):
    Ps = []
    for s in range(3):
        P = np.zeros((len(y), 3))
        for f in range(5):
            d = [B[n]["folds"][(s, f)] for n in ns]; tr, te = d[0]["tr"], d[0]["te"]
            Z = np.log(np.hstack([x["Z"] for x in d]) + 1e-6); Zt = np.log(np.hstack([x["Zt"] for x in d]) + 1e-6)
            P[te] = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Z, y[tr]).predict_proba(Zt)
        Ps.append(P)
    return np.mean(Ps, 0)
P = {"stack": stack(["mc", "sig"]), "stack_skin": stack(["mc_skin", "sig"]), "stack_all": stack(["mc_masked", "sig"]),
     "mg": B["mc"]["P"], "mg_skin": B["mc_skin"]["P"], "mg_all": B["mc_masked"]["P"]}
import sys; sys.path.insert(0, os.path.join(ROOT, "src", "models")); import importlib.util
spec = importlib.util.spec_from_file_location("bb", os.path.join(ROOT, "src", "models", "bcmid_baseline.py"))
cases_order = None
# case order of the caches = bcmid_baseline.load_cases() order; recover it from the baseline module
sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]; bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
order = bb.load_cases().case_id.astype(str).values
groups = np.array([str(int(re.match(r"^(\d+)y", c).group(1))) for c in order]); ug = np.unique(groups); gidx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.default_rng(0); BOOT = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000)]
rows = []
for k, p in P.items():
    v = [macro(y[ix], p[ix]) for ix in BOOT]
    rows.append(dict(model=k, macro=macro(y, p), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), **{f"auc{j}": roc_auc_score(y == j, p[:, j]) for j in range(3)}))
    pd.DataFrame(p, columns=["p0", "p1", "p2"]).assign(case_id=order, y=y).to_csv(os.path.join(ROOT, "results", "oof", f"markers_{k}.csv"), index=False)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/marker_metrics.csv", index=False); print(T.round(3).to_string(index=False))
cmp = []
for a, b in (("stack", "stack_skin"), ("stack", "stack_all"), ("mg", "mg_skin"), ("mg", "mg_all")):
    for cls in ("macro", 2):
        f = (lambda yy, pp: macro(yy, pp)) if cls == "macro" else (lambda yy, pp: roc_auc_score(yy == 2, pp[:, 2]))
        d = np.array([f(y[ix], P[a][ix]) - f(y[ix], P[b][ix]) for ix in BOOT])
        pv = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / len(BOOT))
        cmp.append(dict(a=a, b=b, metric="macro" if cls == "macro" else "positive", delta=f(y, P[a]) - f(y, P[b]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=pv))
C = pd.DataFrame(cmp); C.to_csv(f"{OUT}/marker_comparisons.csv", index=False); print(C.round(4).to_string(index=False))
