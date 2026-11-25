import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import sys, pickle, numpy as np, pandas as pd
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]
import importlib.util
spec = importlib.util.spec_from_file_location("bb", SRC("models/bcmid_baseline.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
cases = bb.load_cases(); cid = cases.case_id.tolist(); y = cases.y.values
def agg(keys, E, index=None):
    df = pd.DataFrame(E); df["k"] = keys; g = df.groupby("k"); A = pd.DataFrame(np.concatenate([g.mean().values, g.max().values], 1), index=g.mean().index)
    return A.reindex(index) if index is not None else A
z = np.load(WORK + "/tok/tok_fm_us.npz"); X = agg([str(c) for c in z["case_ids"]], z["emb"], cid).values
C = Counter(v["C"] for v in pickle.load(open(WORK + "/cache5/sig.pkl", "rb"))["folds"].values()).most_common(1)[0][0]
z = np.load(WORK + "/ext/ext_busbra_us.npz"); meta = pd.read_csv(WORK + "/ext/bus_data.csv").set_index("ID")
case = [meta.loc[i[:-4], "Case"] for i in z["ids"]]; A = agg(case, z["emb"]); cm = meta.groupby("Case").agg(b=("BIRADS", "max"), p=("Pathology", "first")).loc[A.index]
ey = cm.b.map({2: 0, 3: 1, 4: 2, 5: 2}).values; path = (cm.p == "malignant").astype(int).values
m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(X, y)
def macro(y, P): return np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
def boot(fn, n): r = np.random.default_rng(0); return np.percentile([fn(r.integers(0, n, n)) for _ in range(2000)], [2.5, 97.5])
rows = []
for al in (False, True):
    Xe = (A.values - A.values.mean(0)) / (A.values.std(0) + 1e-6) * X.std(0) + X.mean(0) if al else A.values
    P = m.predict_proba(Xe); lo, hi = boot(lambda ix: macro(ey[ix], P[ix]), len(ey)); mlo, mhi = boot(lambda ix: roc_auc_score(path[ix], P[ix, 2]), len(ey))
    rows.append(dict(model="MedSigLIP (FM-Stack US branch)", align=al, macro=macro(ey, P), lo=lo, hi=hi, auc_pos=roc_auc_score(ey == 2, P[:, 2]), malig=roc_auc_score(path, P[:, 2]), m_lo=mlo, m_hi=mhi))
R = pd.DataFrame(rows); print("C", C); print(R.round(3).to_string(index=False)); R.to_csv(WORK + "/final/stats/table_external_bus_v3.csv", index=False)
