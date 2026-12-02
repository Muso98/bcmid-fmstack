"""Sensitivity analyses: prior-corrected calibration/DCA, BI-RADS 6 excluded, BI-RADS 0 vs 3, confounder-subset CIs/tests,
image-count shortcut, meta-learner weights, per-seed/fold dispersion, external training data. Needs <BCMID_WORK>/cache5 (base_cache.py).
Additional analyses (all from stored out-of-fold predictions / base-learner caches; no retraining
except the meta-learner refits used to read its coefficients)."""
import warnings; warnings.filterwarnings("ignore")
import json, pickle, re, zipfile, io, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); WORK = os.environ.get("BCMID_WORK", os.path.join(ROOT, "work"))
F = os.environ.get("BCMID_OOF", os.path.join(ROOT, "results", "oof")); OUT = os.path.join(ROOT, "results", "tables", "review"); os.makedirs(OUT, exist_ok=True)
KEYS = ["stack2", "stack3", "lr_concat", "mlp_concat", "lr_sig", "lr_mc", "cnn_concat", "iia", "concept"]
D = {k: pd.read_csv(f"{F}/{k}.csv", dtype={"case_id": str}) for k in KEYS}
cid = D["stack2"].case_id.values; y = D["stack2"].y.values; P = {k: d[["p0", "p1", "p2"]].values for k, d in D.items()}
lab = pd.read_csv(os.path.join(ROOT, "splits", "cases_patients_labels.csv"), dtype={"case_id": str}).set_index("case_id").loc[cid]
birads = lab.birads.values
pat = np.array([str(int(re.match(r"^(\d+)y", c).group(1))) for c in cid])
rng0 = np.random.default_rng(0)
def boots(mask=None, B=2000, seed=0):
    idx = np.arange(len(y)) if mask is None else np.where(mask)[0]
    g = pat[idx]; ug = np.unique(g); gi = {u: idx[g == u] for u in ug}; r = np.random.default_rng(seed)
    return [np.concatenate([gi[u] for u in r.choice(ug, len(ug))]) for _ in range(B)]
def macro(yy, PP, classes=(0, 1, 2)): return np.mean([roc_auc_score(yy == k, PP[:, k]) for k in classes])
def ci_of(fn, BS):
    v = []
    for ix in BS:
        try: v.append(fn(ix))
        except ValueError: pass
    return np.percentile(v, [2.5, 97.5])
def paired(fn_a, fn_b, BS):
    d = []
    for ix in BS:
        try: d.append(fn_a(ix) - fn_b(ix))
        except ValueError: pass
    d = np.array(d); p = max(1 / len(d), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return np.percentile(d, [2.5, 97.5]), p
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.zeros(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
R = {}

# 1) calibration: prior correction (class-balanced training -> training prevalence) + DCA
prior = np.bincount(y, minlength=3) / len(y)
def prior_correct(PP):
    Q = PP * prior / (1 / 3); return Q / Q.sum(1, keepdims=True)
def ece(yy, PP, nb=10):
    conf, pred = PP.max(1), PP.argmax(1); e = 0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / nb)
        if m.any(): e += m.mean() * abs((pred[m] == yy[m]).mean() - conf[m].mean())
    return e
brier = lambda yy, PP: float(np.mean(np.sum((PP - np.eye(3)[yy]) ** 2, 1)))
cal = []
for k in ["stack2", "stack3", "lr_concat", "mlp_concat", "cnn_concat", "iia"]:
    Q = prior_correct(P[k])
    cal.append(dict(model=k, ece=ece(y, P[k]), brier=brier(y, P[k]), ece_pc=ece(y, Q), brier_pc=brier(y, Q),
                    macro=macro(y, P[k]), macro_pc=macro(y, Q), mean_p_pos=P[k][:, 2].mean(), mean_p_pos_pc=Q[:, 2].mean()))
R["calibration"] = pd.DataFrame(cal); R["calibration"].to_csv(f"{OUT}/calibration_prior_corrected.csv", index=False)
th = np.linspace(0.02, 0.6, 59); yp = (y == 2).astype(int); prev = yp.mean()
dca = {"threshold": th.tolist(), "treat_all": (prev - (1 - prev) * th / (1 - th)).tolist()}
for k in ["stack2", "stack3", "lr_concat", "cnn_concat", "iia"]:
    Q = prior_correct(P[k]); dca[k] = [float(((Q[:, 2] >= t) & (yp == 1)).mean() - ((Q[:, 2] >= t) & (yp == 0)).mean() * t / (1 - t)) for t in th]
json.dump(dca, open(f"{OUT}/decision_curve_prior_corrected.json", "w"))
nb = pd.DataFrame({k: dca[k] for k in dca if k != "threshold"}, index=np.round(th, 2))
R["dca"] = nb.loc[[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]

# 2) BI-RADS 6 excluded (re-evaluation, models not retrained)
m6 = birads != 6; BS6 = boots(m6); rows = []
for k in ["stack2", "lr_concat", "lr_sig", "lr_mc", "cnn_concat", "iia"]:
    yy, PP = y[m6], P[k][m6]; lo, hi = ci_of(lambda ix: macro(y[ix], P[k][ix]), BS6)
    rows.append(dict(model=k, n=int(m6.sum()), n_pos=int((yy == 2).sum()), macro=macro(yy, PP), lo=lo, hi=hi, auc_pos=roc_auc_score(yy == 2, PP[:, 2]),
                     macro_all=macro(y, P[k]), auc_pos_all=roc_auc_score(y == 2, P[k][:, 2])))
R["no_birads6"] = pd.DataFrame(rows)
(lo_, hi_), p_ = paired(lambda ix: macro(y[ix], P["stack2"][ix]), lambda ix: macro(y[ix], P["lr_sig"][ix]), BS6)
R["no_birads6_vs_us"] = dict(delta=macro(y[m6], P["stack2"][m6]) - macro(y[m6], P["lr_sig"][m6]), lo=lo_, hi=hi_, p=p_)
(lo_, hi_), p_ = paired(lambda ix: macro(y[ix], P["stack2"][ix]), lambda ix: macro(y[ix], P["cnn_concat"][ix]), BS6)
R["no_birads6_vs_cnn"] = dict(delta=macro(y[m6], P["stack2"][m6]) - macro(y[m6], P["cnn_concat"][m6]), lo=lo_, hi=hi_, p=p_)

# 3) BI-RADS 0 vs 3 inside the indeterminate class
rows = []
for k in ["stack2", "lr_concat", "lr_sig", "lr_mc", "cnn_concat"]:
    for b in (0, 3):
        mb = birads == b; mr = y == 0
        sel = mb | mr
        rows.append(dict(model=k, birads=b, n=int(mb.sum()), auc_vs_routine=roc_auc_score(mb[sel], P[k][sel, 1]),
                         auc_indet_ovr=roc_auc_score(mb[(mb) | (y != 1)], P[k][(mb) | (y != 1), 1]),
                         pred_indet=float((P[k][mb].argmax(1) == 1).mean()), pred_pos=float((P[k][mb].argmax(1) == 2).mean()),
                         pred_routine=float((P[k][mb].argmax(1) == 0).mean())))
R["birads0_3"] = pd.DataFrame(rows)

# 4) homogeneous subset (scanner A & <=2020): CIs + paired tests (re-evaluation of full-cohort models)
meta = pd.read_csv(os.path.join(ROOT, "splits", "case_meta.csv"), dtype={"case_id": str}).set_index("case_id").loc[cid]
ms = (meta.scB.values == 0) & (meta.year.values <= 2020); BSs = boots(ms); rows = []
for k in ["stack2", "stack3", "lr_concat", "mlp_concat", "lr_sig", "lr_mc", "cnn_concat", "iia", "concept"]:
    lo, hi = ci_of(lambda ix: macro(y[ix], P[k][ix]), BSs); rows.append(dict(model=k, macro=macro(y[ms], P[k][ms]), lo=lo, hi=hi))
R["subset"] = pd.DataFrame(rows)
cmp = []
for b in ["lr_concat", "mlp_concat", "lr_sig", "lr_mc", "cnn_concat", "concept", "iia"]:
    (lo, hi), p = paired(lambda ix: macro(y[ix], P["stack2"][ix]), lambda ix: macro(y[ix], P[b][ix]), BSs)
    cmp.append(dict(b=b, delta=macro(y[ms], P["stack2"][ms]) - macro(y[ms], P[b][ms]), lo=lo, hi=hi, p=p))
(lo, hi), p = paired(lambda ix: macro(y[ix], P["stack3"][ix]), lambda ix: macro(y[ix], P["stack2"][ix]), BSs)
cmp.append(dict(b="stack3 vs stack2", delta=macro(y[ms], P["stack3"][ms]) - macro(y[ms], P["stack2"][ms]), lo=lo, hi=hi, p=p))
C = pd.DataFrame(cmp); C["p_holm"] = holm(C.p.values); R["subset_cmp"] = C
R["subset_n"] = dict(n=int(ms.sum()), pos=int((y[ms] == 2).sum()), indet=int((y[ms] == 1).sum()))

# 5) images per case vs label (possible shortcut via mean||max pooling)
cnt = pd.read_csv(os.path.join(ROOT, "splits", "case_image_counts.csv"), dtype={"case_id": str}).set_index("case_id").loc[cid].rename(columns={"n_mg_images": "mg", "n_us_images": "us"})
from scipy.stats import kruskal
R["counts_by_class"] = cnt.assign(y=y).groupby("y")[["mg", "us"]].agg(["mean", "median"])
R["counts_kruskal"] = dict(mg=kruskal(*[cnt.mg.values[y == k] for k in range(3)]).pvalue, us=kruskal(*[cnt.us.values[y == k] for k in range(3)]).pvalue)
Xc = np.c_[cnt.mg.values, cnt.us.values, np.log1p(cnt.us.values)]; Pc = np.zeros((len(y), 3)); Ps = []
for s in (0, 1, 2):
    Pc = np.zeros((len(y), 3))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(Xc, y, pat):
        Pc[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xc[tr], y[tr]).predict_proba(Xc[te])
    Ps.append(Pc)
Pc = np.mean(Ps, 0); lo, hi = ci_of(lambda ix: macro(y[ix], Pc[ix]), boots())
R["counts_only"] = dict(macro=macro(y, Pc), lo=lo, hi=hi, auc_pos=roc_auc_score(y == 2, Pc[:, 2]), auc_indet=roc_auc_score(y == 1, Pc[:, 1]))
# FM-Stack within strata of US image count (<=2 vs >2)
strata = {}
for nm, mk in (("us<=2", cnt.us.values <= 2), ("us>2", cnt.us.values > 2)):
    strata[nm] = dict(n=int(mk.sum()), stack2=macro(y[mk], P["stack2"][mk]), lr_concat=macro(y[mk], P["lr_concat"][mk]), cnn=macro(y[mk], P["cnn_concat"][mk]))
R["count_strata"] = strata
# residual check: does the image count add information beyond FM-Stack? (cross-fitted LR on [log P_stack2, counts])
Xr = np.c_[np.log(P["stack2"] + 1e-6), Xc]; Pr = np.zeros((len(y), 3))
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xr, y, pat):
    Pr[te] = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(Xr[tr], y[tr]).predict_proba(Xr[te])
Pr0 = np.zeros((len(y), 3)); X0 = np.log(P["stack2"] + 1e-6)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X0, y, pat):
    Pr0[te] = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(X0[tr], y[tr]).predict_proba(X0[te])
R["counts_added"] = dict(without=macro(y, Pr0), with_counts=macro(y, Pr))

# 6) meta-learner coefficients (3 x 6) refitted exactly as in FM-Stack, per seed x outer fold
B = {n: pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb")) for n in ["mc", "sig"]}
W = []; per_seed = {}
for s in (0, 1, 2):
    Pseed = np.zeros((len(y), 3))
    for f in range(5):
        d = [B[n]["folds"][(s, f)] for n in ("mc", "sig")]; tr, te = d[0]["tr"], d[0]["te"]
        Z = np.log(np.hstack([x["Z"] for x in d]) + 1e-6); Zt = np.log(np.hstack([x["Zt"] for x in d]) + 1e-6)
        m = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Z, B["mc"]["y"][tr]); W.append(m.coef_)
        Pseed[te] = m.predict_proba(Zt)
    per_seed[s] = Pseed
yB = B["mc"]["y"]; assert (yB == y).all()
W = np.array(W); R["meta_mean"] = pd.DataFrame(W.mean(0), index=["routine", "indet", "pos"],
    columns=["MG:logp_R", "MG:logp_I", "MG:logp_P", "US:logp_R", "US:logp_I", "US:logp_P"])
R["meta_sd"] = pd.DataFrame(W.std(0), index=R["meta_mean"].index, columns=R["meta_mean"].columns)
# modality share per class: |weights| on own-class log-prob of each modality
R["meta_own"] = pd.DataFrame({"MG own": [W[:, k, k].mean() for k in range(3)], "US own": [W[:, k, 3 + k].mean() for k in range(3)],
                              "MG own sd": [W[:, k, k].std() for k in range(3)], "US own sd": [W[:, k, 3 + k].std() for k in range(3)]}, index=["routine", "indet", "pos"])

# 7) per-seed results and fold dispersion
rows = []
for s in (0, 1, 2):
    rows.append(dict(model="stack2", seed=s, macro=macro(y, per_seed[s])))
    for n, key in (("mc", "lr_mc"), ("sig", "lr_sig")):
        Pp = np.zeros((len(y), 3))
        for f in range(5): d = B[n]["folds"][(s, f)]; Pp[d["te"]] = d["Zt"]
        rows.append(dict(model=key, seed=s, macro=macro(y, Pp)))
def from_oof(df, key):
    out = []
    for s, g in df.groupby("seed"):
        g = g.set_index("case_id").loc[cid]; out.append(dict(model=key, seed=int(s), macro=macro(y, g[["p0", "p1", "p2"]].values)))
    folds = [macro(g.y.values, g[["p0", "p1", "p2"]].values) for _, g in df.groupby(["seed", "fold"])]
    return out, folds
cnn = pd.read_csv(os.path.join(F, "per_seed", "cnn_concat.csv"), dtype={"case_id": str})
iia = pd.read_csv(os.path.join(F, "per_seed", "iia.csv"), dtype={"case_id": str})
r1, fc = from_oof(cnn, "cnn_concat"); r2, fi = from_oof(iia, "iia"); rows += r1 + r2
R["per_seed"] = pd.DataFrame(rows).pivot(index="model", columns="seed", values="macro")
# fold dispersion for FM-Stack
fs = []
for s in (0, 1, 2):
    for f in range(5):
        te = B["mc"]["folds"][(s, f)]["te"]; fs.append(macro(y[te], per_seed[s][te]))
R["fold_sd"] = dict(stack2=(np.mean(fs), np.std(fs, ddof=1), min(fs), max(fs)), cnn_concat=(np.mean(fc), np.std(fc, ddof=1), min(fc), max(fc)),
                    iia=(np.mean(fi), np.std(fi, ddof=1), min(fi), max(fi)))

# 8) external labelled data added to base learners
E = {n: pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb"))["P"] for n in ["mc", "mc+ext1.0", "sig", "sig+ext1.0", "mc+ext0.5", "sig+ext0.5"]}
BSa = boots(); ext = {}
for a, b in (("mc+ext1.0", "mc"), ("mc+ext0.5", "mc"), ("sig+ext1.0", "sig"), ("sig+ext0.5", "sig")):
    (lo, hi), p = paired(lambda ix: macro(y[ix], E[a][ix]), lambda ix: macro(y[ix], E[b][ix]), BSa)
    ext[a] = dict(base=macro(y, E[b]), with_ext=macro(y, E[a]), lo=lo, hi=hi, p=p)
R["ext_added"] = pd.DataFrame(ext).T

pd.set_option("display.width", 200)
for k, v in R.items():
    print("\n=====", k); print(v.round(3) if hasattr(v, "round") else {a: (np.round(b, 3) if not isinstance(b, dict) else {c: np.round(e, 3) for c, e in b.items()}) for a, b in v.items()})
# (CSV outputs only)
for k, v in R.items():
    (v if isinstance(v, pd.DataFrame) else pd.Series(v, dtype=object).to_frame("value")).to_csv(f"{OUT}/{k}.csv")
print("written to", OUT)
