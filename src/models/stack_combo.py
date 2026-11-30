import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import pickle, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
B = {n: pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb")) for n in ["mc","mc_tiles","mc_all","dino_mg","bmc_mg","sig","sig_tta","dino_us","bmc_us"]}
y = B["mc"]["y"]
def macro(y, P): return np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
def stack(names, C=1.0):
    Ps = []
    for s in (0, 1, 2):
        P = np.zeros((len(y), 3))
        for f in range(5):
            d = [B[n]["folds"][(s, f)] for n in names]; tr, te = d[0]["tr"], d[0]["te"]
            Z = np.log(np.hstack([x["Z"] for x in d]) + 1e-6); Zt = np.log(np.hstack([x["Zt"] for x in d]) + 1e-6)
            P[te] = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(Z, y[tr]).predict_proba(Zt)
        Ps.append(P)
    return np.mean(Ps, 0)
combos = {"REF mc+sig": ["mc","sig"],
  "mc_tiles+sig": ["mc_tiles","sig"], "mc+mc_tiles+sig": ["mc","mc_tiles","sig"],
  "mc+sig_tta": ["mc","sig_tta"],
  "mc+dino_mg+sig": ["mc","dino_mg","sig"], "mc+sig+dino_us": ["mc","sig","dino_us"], "mc+sig+bmc_us": ["mc","sig","bmc_us"],
  "mc+bmc_mg+sig": ["mc","bmc_mg","sig"],
  "MG3+sig": ["mc","mc_tiles","dino_mg","sig"],
  "mc+tiles+dino | sig+bmc_us": ["mc","mc_tiles","dino_mg","sig","bmc_us"],
  "ALL9": list(B)}
R = {}; ref = None
for k, ns in combos.items():
    for C in (1.0, 0.1):
        P = stack(ns, C); R[(k, C)] = P
        print(f"{k:28s} C={C:<4} macro {macro(y,P):.3f}  per-class {[round(roc_auc_score(y==j,P[:,j]),3) for j in range(3)]}  bal {balanced_accuracy_score(y,P.argmax(1)):.3f}", flush=True)
pickle.dump(R, open(WORK + "/cache5/combos.pkl", "wb"))
