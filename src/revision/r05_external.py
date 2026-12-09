import sys, re, pickle, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
from collections import Counter
R = {}
c, f, e = tok(WORK + '/tok/tok_fm_mg.npz'); XMG = pool(c, e); c, f, e = tok(WORK + '/tok/tok_fm_us.npz'); XUS = pool(c, e)
Cmode = lambda n: Counter(v["C"] for v in pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb"))["folds"].values()).most_common(1)[0][0]
mMG = lr(Cmode("mc")).fit(XMG, Y); mUS = lr(Cmode("sig")).fit(XUS, Y)
def aggk(keys, E):
    df = pd.DataFrame(E); df["k"] = keys; g = df.groupby("k"); return pd.DataFrame(np.concatenate([g.mean().values, g.max().values], 1), index=g.mean().index)
# KAU-BCMD: label folders BIRAD1 / Birad3 / Birad4 / Birad5 (no BI-RADS 2 folder in the release); woman-level label = highest category
z = np.load(WORK + '/ext/ext_kau_mg.npz', allow_pickle=True)
pid = lambda i: re.match(r"^\d+_(BC\d+)", i.split("|")[1].replace(" ", "")).group(1)
cat = {"BIRAD1": 1, "Birad3": 3, "Birad4": 4, "Birad5": 5}
K = aggk([pid(i) for i in z["ids"]], z["emb"])
kb = pd.Series({p: 0 for p in K.index})
for i in z["ids"]: kb[pid(i)] = max(kb[pid(i)], cat[i.split("|")[0]])
old = pd.Series({pid(i): cat[i.split("|")[0]] for i in z["ids"]})       # previous code: last folder wins
R["kau_multi_label_women"] = int((pd.Series([pid(i) for i in z["ids"]]).groupby(lambda x: x).size() > 0).sum())
R["kau_label_changed"] = int((old.loc[K.index] != kb.loc[K.index]).sum())
ky = kb.loc[K.index].map({1: 0, 3: 1, 4: 2, 5: 2}).values
R["kau_counts"] = dict(birads=kb.value_counts().sort_index().to_dict(), classes=np.bincount(ky).tolist(), images=len(z["ids"]),
                       women_multi_folder=int(sum(len({cat[i.split('|')[0]] for i in z['ids'] if pid(i) == p}) > 1 for p in K.index)))
# BUS-BRA: one or two lesion-centred crops per case; case label = highest BI-RADS; pathology available for every case
zb = np.load(WORK + '/ext/ext_busbra_us.npz', allow_pickle=True); mb = pd.read_csv(WORK + '/ext/bus_data.csv').set_index("ID")
case = [mb.loc[i[:-4], "Case"] for i in zb["ids"]]; Bm = aggk(case, zb["emb"])
cm = mb.groupby("Case").agg(b=("BIRADS", "max"), p=("Pathology", "first")).loc[Bm.index]
by = cm.b.map({2: 0, 3: 1, 4: 2, 5: 2}).values; path = (cm.p == "malignant").astype(int).values
R["bus_counts"] = dict(birads=cm.b.value_counts().sort_index().to_dict(), classes=np.bincount(by).tolist(), malignant=int(path.sum()), cases=len(by), images=len(zb["ids"]))
def align_stats(Xs): return Xs.mean(0), Xs.std(0) + 1e-6
def apply(X, mu, sd, Xref): return (X - mu) / sd * Xref.std(0) + Xref.mean(0)
def evaluate(name, Xe, ye, model, Xref, extra=None):
    rows = []
    P0 = model.predict_proba(Xe); mu, sd = align_stats(Xe); P1 = model.predict_proba(apply(Xe, mu, sd, Xref))
    rows += [dict(dataset=name, setting="no alignment", macro=macro(ye, P0)), dict(dataset=name, setting="whole-set alignment", macro=macro(ye, P1))]
    rng = np.random.default_rng(0)
    for n in (20, 50, 100):
        v = []
        for _ in range(200):
            b = rng.choice(len(ye), n, replace=False); rest = np.setdiff1d(np.arange(len(ye)), b); mu, sd = align_stats(Xe[b])
            v.append(macro(ye[rest], model.predict_proba(apply(Xe[rest], mu, sd, Xref))))
        rows.append(dict(dataset=name, setting=f"random batch of {n} (class-agnostic)", macro=np.mean(v), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    # class-mix sensitivity: batches of 50 with a fixed class mix
    for mix_name, w in [("routine only", (1, 0, 0)), ("1:1:1", (1, 1, 1)), ("positive-enriched 1:1:2", (1, 1, 2))]:
        v = []
        for _ in range(200):
            w_ = np.array(w, float) / sum(w); k = np.round(w_ * 50).astype(int); b = []
            for j in range(3):
                pool_j = np.where(ye == j)[0]
                if k[j]: b += list(rng.choice(pool_j, min(k[j], len(pool_j)), replace=False))
            b = np.array(b); rest = np.setdiff1d(np.arange(len(ye)), b); mu, sd = align_stats(Xe[b])
            v.append(macro(ye[rest], model.predict_proba(apply(Xe[rest], mu, sd, Xref))))
        rows.append(dict(dataset=name, setting=f"batch of 50, {mix_name}", macro=np.mean(v), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    if extra is not None:
        rows.append(dict(dataset=name, setting="malignancy (pathology), no alignment", macro=roc_auc_score(extra, P0[:, 2])))
        rows.append(dict(dataset=name, setting="malignancy (pathology), whole-set alignment", macro=roc_auc_score(extra, P1[:, 2])))
    return rows
rows = evaluate("KAU-BCMD (MG)", K.values, ky, mMG, XMG) + evaluate("BUS-BRA (US)", Bm.values, by, mUS, XUS, extra=path)
# KAU bootstrap CIs (woman level) for the corrected labels
r = np.random.default_rng(0); Xa = apply(K.values, *align_stats(K.values), XMG)
for nm, Xe in [("no alignment", K.values), ("whole-set alignment", Xa)]:
    P_ = mMG.predict_proba(Xe); v = [macro(ky[ix], P_[ix]) for ix in [r.integers(0, len(ky), len(ky)) for _ in range(2000)]]
    rows.append(dict(dataset="KAU-BCMD (MG) CI", setting=nm, macro=macro(ky, P_), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5),
                     pos=roc_auc_score(ky == 2, P_[:, 2]), indet=roc_auc_score(ky == 1, P_[:, 1]), routine=roc_auc_score(ky == 0, P_[:, 0])))
R["external"] = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(json.dumps({k: v for k, v in R.items() if k != "external"}, indent=1, default=str)); print(R["external"].round(3).to_string())
pickle.dump(R, open(WORK + '/rev_external.pkl', 'wb'))
