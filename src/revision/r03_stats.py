"""Full-cohort statistics requested in review: per-class CIs and paired tests, CV-aware (corrected repeated-CV) tests,
single-seed results, meta-learner identifiability (clr / log-odds inputs, drop-modality importance), C distribution,
training-fold prior correction, calibration with adaptive bins, macro-F1, US-frame strata, minimum detectable difference,
LoRA-Stack from stored LoRA predictions."""
import sys, pickle, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
from sklearn.metrics import f1_score, balanced_accuracy_score
from scipy import stats as st
R = {}
FO = pickle.load(open(WORK + '/rev_full.pkl', 'rb')); fm, fu = FO["mg"], FO["us"]
PM, PMs = oof(fm, len(Y)); PU, PUs = oof(fu, len(Y)); PS, PSs, MODELS = stack([fm, fu], Y, return_models=True)
OOF = ROOT + "/results/oof"
def load(n): d = pd.read_csv(f"{OOF}/{n}.csv", dtype={"case_id": str}).set_index("case_id").loc[CID]; return d[["p0", "p1", "p2"]].values
P = {"FM-Stack": PS, "Early fusion (LR)": load("lr_concat"), "MLP fusion": load("mlp_concat"), "US only": PU, "MG only": PM,
     "FM-Stack+": load("stack3"), "CNN fusion": load("cnn_concat"), "MDL-IIA-style": load("iia"), "Concept bottleneck": load("concept"),
     "LoRA fusion": load("lora_fusion"), "LoRA US": load("lora_us"), "LoRA MG": load("lora_mg")}
assert np.allclose(P["FM-Stack"], load("stack2"), atol=1e-8)
BS = boots()
# ---- 1) per-class AUROC with CIs for every model; paired per-class tests
rows = []
for k, Q in P.items():
    r = dict(model=k, macro=macro(Y, Q)); lo, hi = ci(lambda ix: macro(Y[ix], Q[ix]), BS); r.update(macro_lo=lo, macro_hi=hi)
    for j, nm in enumerate(["routine", "indet", "pos"]):
        r[nm] = roc_auc_score(Y == j, Q[:, j]); lo, hi = ci(lambda ix: roc_auc_score(Y[ix] == j, Q[ix, j]), BS); r[nm + "_lo"], r[nm + "_hi"] = lo, hi
    pred = Q.argmax(1); r.update(bal_acc=balanced_accuracy_score(Y, pred), macro_f1=f1_score(Y, pred, average="macro"))
    rows.append(r)
R["perclass"] = pd.DataFrame(rows)
pc = []
for a, b in [("US only", "MG only"), ("FM-Stack", "US only"), ("FM-Stack", "MG only"), ("FM-Stack", "Early fusion (LR)"), ("LoRA US", "LoRA MG"), ("FM-Stack", "LoRA fusion")]:
    for j, nm in enumerate(["routine", "indet", "pos"]):
        (lo, hi), p, sd = paired(lambda ix: roc_auc_score(Y[ix] == j, P[a][ix, j]), lambda ix: roc_auc_score(Y[ix] == j, P[b][ix, j]), BS)
        pc.append(dict(a=a, b=b, cls=nm, delta=roc_auc_score(Y == j, P[a][:, j]) - roc_auc_score(Y == j, P[b][:, j]), lo=lo, hi=hi, p=p))
pc = pd.DataFrame(pc)
pc["p_holm_within_pair"] = pc.groupby(["a", "b"]).p.transform(lambda s: holm(s.values))
R["perclass_paired"] = pc
# ---- 2) single-seed results and corrected repeated-CV tests (Nadeau & Bengio)
def fold_scores_from_seeds(Ps_list):
    out = {}
    for s in range(3):
        for (s_, f), d in fm.items():
            if s_ == s: out[(s, f)] = macro(Y[d["te"]], Ps_list[s][d["te"]])
    return out
def perseed_file(n):
    d = pd.read_csv(f"{OOF}/per_seed/{n}.csv", dtype={"case_id": str}); idx = {c: i for i, c in enumerate(CID)}
    Ps = []
    for s in range(3):
        Q = np.full((len(Y), 3), np.nan); g = d[d.seed == s]
        if "role" in g: g = g[g.role == "test"]
        Q[[idx[c] for c in g.case_id]] = g[["p0", "p1", "p2"]].values; Ps.append(Q)
    return Ps
lp = pd.read_csv(f"{OOF}/per_seed/lora_preds.csv", dtype={"case_id": str})
def lora_seeds(run):
    idx = {c: i for i, c in enumerate(CID)}; Ps = []
    for s in range(3):
        Q = np.full((len(Y), 3), np.nan); g = lp[(lp.run == run) & (lp.seed == s) & (lp.role == "test")]
        Q[[idx[c] for c in g.case_id]] = g[["p0", "p1", "p2"]].values; Ps.append(Q)
    return Ps
FE = pickle.load(open(WORK + '/rev_subsets.pkl', 'rb'))["full"] if False else None
SEEDS = {"FM-Stack": PSs, "US only": PUs, "MG only": PMs, "CNN fusion": perseed_file("cnn_concat"), "MDL-IIA-style": perseed_file("iia"),
         "LoRA fusion": lora_seeds("fusion")}
R["SEEDS_KEYS"] = list(SEEDS)
ss = []
for k, Ps in SEEDS.items():
    v = [macro(Y[~np.isnan(Q[:, 0])], Q[~np.isnan(Q[:, 0])]) for Q in Ps]
    fs = list(fold_scores_from_seeds(Ps).values())
    ss.append(dict(model=k, seed0=v[0], seed1=v[1], seed2=v[2], seed_mean=np.mean(v), fold_mean=np.mean(fs), fold_sd=np.std(fs, ddof=1), averaged=macro(Y, np.nanmean(Ps, 0))))
R["single_seed"] = pd.DataFrame(ss)
def nb_test(A, B):
    fa, fb = fold_scores_from_seeds(A), fold_scores_from_seeds(B); d = np.array([fa[k] - fb[k] for k in fa]); J = len(d)
    n_te = len(Y) / 5; n_tr = len(Y) - n_te; var = (1 / J + n_te / n_tr) * d.var(ddof=1)
    t = d.mean() / np.sqrt(var); p = 2 * st.t.sf(abs(t), J - 1); half = st.t.ppf(0.975, J - 1) * np.sqrt(var)
    return dict(delta=d.mean(), lo=d.mean() - half, hi=d.mean() + half, p=p)
R["SEEDS"] = None
R["_store"] = dict(PSs=PSs, PUs=PUs, PMs=PMs)
pickle.dump(dict(SEEDS=SEEDS, fm=fm, fu=fu), open(WORK + '/rev_seeds.pkl', 'wb'))
nb = []
for b in ["US only", "MG only", "CNN fusion", "MDL-IIA-style", "LoRA fusion"]:
    nb.append(dict(comparison=f"FM-Stack vs {b}", **nb_test(SEEDS["FM-Stack"], SEEDS[b])))
R["nadeau_bengio"] = pd.DataFrame(nb)
# ---- 3) meta-learner identifiability
mt = []
for how in ["log", "clr", "logodds2"]:
    Q, _ = stack([fm, fu], Y, transform=how); mt.append(dict(inputs=how, macro=macro(Y, Q), **{c: roc_auc_score(Y == j, Q[:, j]) for j, c in enumerate(["routine", "indet", "pos"])}))
R["meta_inputs"] = pd.DataFrame(mt)
# coefficients under clr: own-class weight of MG and US per output class
coef = []
for how in ["log", "clr"]:
    W = []
    for s in range(3):
        for key in [k for k in fm if k[0] == s]:
            d = [fm[key], fu[key]]; Z = tf(np.hstack([x["Z"] for x in d]), how)
            W.append(LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Z, Y[d[0]["tr"]]).coef_)
    W = np.stack(W)
    for j, c in enumerate(["routine", "indet", "pos"]):
        coef.append(dict(inputs=how, cls=c, mg_own=W[:, j, j].mean(), mg_own_sd=W[:, j, j].std(), us_own=W[:, j, 3 + j].mean(), us_own_sd=W[:, j, 3 + j].std(),
                         mg_norm=np.linalg.norm(W[:, j, :3], axis=1).mean(), us_norm=np.linalg.norm(W[:, j, 3:], axis=1).mean()))
R["meta_coef"] = pd.DataFrame(coef)
# drop-modality importance: replace one modality's meta inputs by its training mean (log inputs), per-class AUROC drop
di = []
for drop in ["MG", "US"]:
    Ps = []
    for s in range(3):
        Q = np.zeros((len(Y), 3))
        for key in [k for k in fm if k[0] == s]:
            d = [fm[key], fu[key]]; Z = tf(np.hstack([x["Z"] for x in d]), "log"); Zt = tf(np.hstack([x["Zt"] for x in d]), "log")
            m = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Z, Y[d[0]["tr"]])
            sl = slice(0, 3) if drop == "MG" else slice(3, 6); Zt = Zt.copy(); Zt[:, sl] = Z[:, sl].mean(0)
            Q[d[0]["te"]] = m.predict_proba(Zt)
        Ps.append(Q)
    Q = np.mean(Ps, 0)
    for j, c in enumerate(["routine", "indet", "pos"]):
        full = roc_auc_score(Y == j, PS[:, j]); new = roc_auc_score(Y == j, Q[:, j])
        (lo, hi), p, _ = paired(lambda ix: roc_auc_score(Y[ix] == j, PS[ix, j]), lambda ix: roc_auc_score(Y[ix] == j, Q[ix, j]), BS)
        di.append(dict(dropped=drop, cls=c, auc_full=full, auc_dropped=new, drop=full - new, lo=lo, hi=hi, p=p))
R["drop_modality"] = pd.DataFrame(di)
# ---- 4) selected C
cd = []
for n, fl in [("MG", fm), ("US", fu)]:
    Cs = [d["C"] for d in fl.values()]; grid = fl[(0, 0)]["CS"]
    cd.append(dict(base=n, grid=str(grid), counts=str(pd.Series(Cs).value_counts().sort_index().to_dict()), at_lower=np.mean([c == grid[0] for c in Cs]), at_upper=np.mean([c == grid[-1] for c in Cs])))
R["C_dist"] = pd.DataFrame(cd)
# ---- 5) prior correction with training-fold prevalence; calibration (10 equal-width and 10 equal-mass bins)
def ece(y, Q, nb=10, adaptive=False):
    conf, pred = Q.max(1), Q.argmax(1); e = 0; counts = []
    edges = np.quantile(conf, np.linspace(0, 1, nb + 1)) if adaptive else np.linspace(0, 1, nb + 1)
    for i in range(nb):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[i]) & (conf <= edges[i + 1])
        counts.append(int(m.sum()))
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e, counts
brier = lambda y, Q: float(np.mean(np.sum((Q - np.eye(3)[y]) ** 2, 1)))
def pc_train(Ps, folds):
    out = []
    for s in range(3):
        Q = Ps[s].copy()
        for (s_, f), d in folds.items():
            if s_ != s: continue
            prior = np.bincount(Y[d["tr"]], minlength=3) / len(d["tr"]); q = Q[d["te"]] * prior * 3; Q[d["te"]] = q / q.sum(1, keepdims=True)
        out.append(Q)
    return np.mean(out, 0)
cal = []
EF = pickle.load(open(WORK + '/rev_subsets.pkl', 'rb'))["full"]
for k, Ps, folds in [("FM-Stack", PSs, fm), ("Early fusion (LR)", EF["seeds"]["early"], fm), ("CNN fusion", SEEDS["CNN fusion"], fm), ("MDL-IIA-style", SEEDS["MDL-IIA-style"], fm)]:
    Q0 = np.nanmean(Ps, 0); Q1 = pc_train(Ps, folds)
    e0, c0 = ece(Y, Q0); a0, _ = ece(Y, Q0, adaptive=True); e1, c1 = ece(Y, Q1); a1, _ = ece(Y, Q1, adaptive=True)
    cal.append(dict(model=k, ece=e0, ece_adaptive=a0, brier=brier(Y, Q0), ece_pc=e1, ece_pc_adaptive=a1, brier_pc=brier(Y, Q1), macro_pc=macro(Y, Q1),
                    bins_uncorrected=str(c0), bins_pc=str(c1), f1_pc=f1_score(Y, Q1.argmax(1), average="macro"), balacc_pc=balanced_accuracy_score(Y, Q1.argmax(1))))
    if k == "FM-Stack":
        from sklearn.metrics import confusion_matrix
        R["confusion_pc"] = confusion_matrix(Y, Q1.argmax(1)).tolist(); R["confusion_argmax"] = confusion_matrix(Y, Q0.argmax(1)).tolist()
        th = [0.05, 0.10, 0.15, 0.19, 0.20, 0.30, 0.40, 0.50]; yp = (Y == 2).astype(int); prev = yp.mean()
        R["dca_pc_train"] = {t: dict(model=float(((Q1[:, 2] >= t) & (yp == 1)).mean() - ((Q1[:, 2] >= t) & (yp == 0)).mean() * t / (1 - t)), treat_all=float(prev - (1 - prev) * t / (1 - t))) for t in th}
        R["prevalence_pos"] = float(prev)
R["calibration"] = pd.DataFrame(cal)
# ---- 6) US-frame and MG-image strata
nus = CNT.n_us_images.values; nmg = CNT.n_mg_images.values
R["us_frames_by_class"] = pd.DataFrame({c: pd.Series(nus[Y == j]).describe() for j, c in enumerate(["routine", "indet", "pos"])}).T
R["us_frames_hist"] = pd.crosstab(np.clip(nus, 0, 8), Y)
strat = []
for nm, m in [("US<=2", nus <= 2), ("US 3-4", (nus >= 3) & (nus <= 4)), ("US>=5", nus >= 5), ("MG=2", nmg == 2), ("MG=2 & US<=2", (nmg == 2) & (nus <= 2)), ("MG=2 & US>=3", (nmg == 2) & (nus >= 3))]:
    BSm = boots(m)
    for k in ["FM-Stack", "US only", "MG only", "Early fusion (LR)"]:
        lo, hi = ci(lambda ix: macro(Y[ix], P[k][ix]), BSm)
        strat.append(dict(stratum=nm, n=int(m.sum()), counts=str(np.bincount(Y[m], minlength=3).tolist()), model=k, macro=macro(Y[m], P[k][m]), lo=lo, hi=hi,
                          pos=roc_auc_score(Y[m] == 2, P[k][m, 2]) if (Y[m] == 2).any() else np.nan))
R["strata"] = pd.DataFrame(strat)
# ---- 7) minimum detectable difference (80% power, two-sided 0.05) from the bootstrap SD of the paired difference
md = []
for b in ["Early fusion (LR)", "US only", "MLP fusion"]:
    (lo, hi), p, sd = paired(lambda ix: macro(Y[ix], P["FM-Stack"][ix]), lambda ix: macro(Y[ix], P[b][ix]), BS)
    md.append(dict(comparison=f"FM-Stack vs {b}", sd=sd, mdd80=(1.96 + 0.84) * sd))
R["mdd"] = pd.DataFrame(md)
# ---- 8) LoRA-Stack from stored single-modality LoRA predictions
def lora_stack(lp, how="innerval"):
    idx = {c: i for i, c in enumerate(CID)}; Ps = []
    for s in range(3):
        Q = np.full((len(Y), 3), np.nan)
        for f in range(5):
            g = lp[(lp.seed == s) & (lp.fold == f)]
            def blk(role):
                a = g[(g.run == "mg") & (g.role == role)].set_index("case_id"); b = g[(g.run == "us") & (g.role == role)].set_index("case_id")
                ids = a.index.intersection(b.index); return ids, np.hstack([a.loc[ids, ["p0", "p1", "p2"]].values, b.loc[ids, ["p0", "p1", "p2"]].values]), a.loc[ids, "y"].values.astype(int)
            ti, Zt, _ = blk("test")
            if how == "innerval":
                vi, Zv, yv = blk("inner_val")
            else:   # cross-fitted on the other outer folds' test predictions of the same seed
                h = lp[(lp.seed == s) & (lp.fold != f) & (lp.role == "test")]
                a = h[h.run == "mg"].set_index("case_id"); b = h[h.run == "us"].set_index("case_id"); vi = a.index.intersection(b.index)
                Zv = np.hstack([a.loc[vi, ["p0", "p1", "p2"]].values, b.loc[vi, ["p0", "p1", "p2"]].values]); yv = a.loc[vi, "y"].values.astype(int)
            m = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(np.log(Zv + 1e-6), yv)
            Q[[idx[c] for c in ti]] = m.predict_proba(np.log(Zt + 1e-6))
        Ps.append(Q)
    return np.nanmean(Ps, 0), Ps
def fm_stack_innerval():   # same construction for the frozen bases: bases fit on the inner-training part, meta on the inner validation split
    Ps = []
    for s in range(3):
        Q = np.zeros((len(Y), 3))
        for f, a, v, te in make_splits(np.ones(len(Y), bool), s, Y):
            Ca, Cb = fm[(s, f)]["C"], fu[(s, f)]["C"]
            ma = lr(Ca).fit(XMG[a], Y[a]); mb = lr(Cb).fit(XUS[a], Y[a])
            Zv = np.log(np.hstack([ma.predict_proba(XMG[v]), mb.predict_proba(XUS[v])]) + 1e-6)
            Zt = np.log(np.hstack([ma.predict_proba(XMG[te]), mb.predict_proba(XUS[te])]) + 1e-6)
            Q[te] = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Zv, Y[v]).predict_proba(Zt)
        Ps.append(Q)
    return np.mean(Ps, 0), Ps
c_, f_, e_ = tok(WORK + '/tok/tok_fm_mg.npz'); XMG = pool(c_, e_); c_, f_, e_ = tok(WORK + '/tok/tok_fm_us.npz'); XUS = pool(c_, e_)
LS, LSs = lora_stack(lp, "innerval"); LX, LXs = lora_stack(lp, "crossfit"); FI, FIs = fm_stack_innerval()
def cross_fit_frozen():
    Ps = []
    for s in range(3):
        Q = np.zeros((len(Y), 3)); Ms = [PMs[s], PUs[s]]
        for f, a, v, te in make_splits(np.ones(len(Y), bool), s, Y):
            oth = np.setdiff1d(np.arange(len(Y)), te)
            m = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(np.log(np.hstack([M[oth] for M in Ms]) + 1e-6), Y[oth])
            Q[te] = m.predict_proba(np.log(np.hstack([M[te] for M in Ms]) + 1e-6))
        Ps.append(Q)
    return np.mean(Ps, 0), Ps
FX, FXs = cross_fit_frozen()
ls = []
for k, Q in [("LoRA-Stack (meta on inner validation)", LS), ("LoRA-Stack (cross-fitted meta)", LX), ("FM-Stack (meta on inner validation)", FI), ("FM-Stack (cross-fitted meta)", FX), ("FM-Stack (nested, main)", PS), ("LoRA fusion (joint)", P["LoRA fusion"])]:
    lo, hi = ci(lambda ix: macro(Y[ix], Q[ix]), BS)
    ls.append(dict(model=k, macro=macro(Y, Q), lo=lo, hi=hi, **{c: roc_auc_score(Y == j, Q[:, j]) for j, c in enumerate(["routine", "indet", "pos"])}))
R["lora_stack"] = pd.DataFrame(ls)
pairs = []
for a, b in [("FM-Stack (meta on inner validation)", LS), ("FM-Stack (cross-fitted meta)", LX)]:
    A = FI if "inner" in a else FX
    (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], A[ix]), lambda ix: macro(Y[ix], b[ix]), BS)
    pairs.append(dict(comparison=f"{a} vs matching LoRA-Stack", delta=macro(Y, A) - macro(Y, b), lo=lo, hi=hi, p=p))
for nm, Q in [("LoRA-Stack (inner val) vs LoRA fusion", LS), ("LoRA-Stack (cross-fit) vs LoRA fusion", LX)]:
    (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], Q[ix]), lambda ix: macro(Y[ix], P["LoRA fusion"][ix]), BS)
    pairs.append(dict(comparison=nm, delta=macro(Y, Q) - macro(Y, P["LoRA fusion"]), lo=lo, hi=hi, p=p))
R["lora_stack_pairs"] = pd.DataFrame(pairs)
pickle.dump(dict(LS=LS, LX=LX, FI=FI, FX=FX), open(WORK + '/rev_lorastack.pkl', 'wb'))
for k in ["_store", "SEEDS"]: R.pop(k, None)
pickle.dump(R, open(WORK + '/rev_stats.pkl', 'wb'))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for k, v in R.items():
    print("\n#####", k); print(v.round(3).to_string() if isinstance(v, pd.DataFrame) else v)
