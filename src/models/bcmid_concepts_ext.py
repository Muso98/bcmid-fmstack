import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import os, re, numpy as np, pandas as pd
exec(open(SRC("models/bcmid_concepts.py")).read().split("# ---- BCMID")[0])
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
cases = pd.read_csv(WORK + "/tok/cases.csv", dtype=str); y = cases.birads.astype(int).map({1: 0, 2: 0, 0: 1, 3: 1, 4: 2, 5: 2, 6: 2}).values
BC = {}
for m in ("mg", "us"):
    z = np.load(f"{WORK}/tok/tok_fm_{m}.npz")
    BC[("concept", m)] = agg(z["case_ids"], concept_scores(z["emb"], m)).loc[cases.case_id].values
    BC[("emb", m)] = agg(z["case_ids"], z["emb"]).loc[cases.case_id].values
# external
z = np.load(WORK + "/ext/ext_kau_mg.npz"); pid = [re.match(r"^\d+_(BC\d+)", i.split("|")[1]).group(1) for i in z["ids"]]
lm = {"BIRAD1": 0, "Birad3": 1, "Birad4": 2, "Birad5": 2}; ky = pd.Series({p: lm[i.split("|")[0]] for p, i in zip(pid, z["ids"])})
EX = {}
Ce, Ee = agg(pid, concept_scores(z["emb"], "mg")), agg(pid, z["emb"])
EX["kau"] = dict(m="mg", concept=Ce.values, emb=Ee.loc[Ce.index].values, y=ky.loc[Ce.index].values)
z = np.load(WORK + "/ext/ext_busbra_us.npz"); meta = pd.read_csv(WORK + "/ext/bus_data.csv").set_index("ID")
case = [meta.loc[i[:-4], "Case"] for i in z["ids"]]; cm = meta.groupby("Case").agg(b=("BIRADS", "max"), p=("Pathology", "first"))
Ce, Ee = agg(case, concept_scores(z["emb"], "us")), agg(case, z["emb"])
EX["bus"] = dict(m="us", concept=Ce.values, emb=Ee.loc[Ce.index].values, y=cm.loc[Ce.index, "b"].map({2: 0, 3: 1, 4: 2, 5: 2}).values,
                 path=(cm.loc[Ce.index, "p"] == "malignant").astype(int).values)
def macro(y, P): return float(np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)]))
def boot(fn, n, B=1000):
    r = np.random.default_rng(0); o = [fn(r.integers(0, n, n)) for _ in range(B)]; return np.percentile(o, [2.5, 97.5])
def align(Xe, Xb): return (Xe - Xe.mean(0)) / (Xe.std(0) + 1e-6) * Xb.std(0) + Xb.mean(0)
rows = []
for key, ex in EX.items():
    m = ex["m"]
    for kind, C in (("concept", 0.1), ("emb", 0.002)):
        for al in (False, True):
            Xb = BC[(kind, m)]; Xe = align(ex[kind], Xb) if al else ex[kind]
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(Xb, y)
            P = clf.predict_proba(Xe); yy = ex["y"]
            r = dict(dataset=key, features=kind, align=al, dim=Xb.shape[1], macro=macro(yy, P), auc_pos=roc_auc_score(yy == 2, P[:, 2]))
            r["lo"], r["hi"] = boot(lambda ix: macro(yy[ix], P[ix]), len(yy))
            if "path" in ex: r["malig"] = roc_auc_score(ex["path"], P[:, 2]); r["m_lo"], r["m_hi"] = boot(lambda ix: roc_auc_score(ex["path"][ix], P[ix, 2]), len(yy))
            rows.append(r)
df = pd.DataFrame(rows); print(df.round(3).to_string(index=False)); df.to_csv(WORK + "/res3/concepts_external.csv", index=False)
