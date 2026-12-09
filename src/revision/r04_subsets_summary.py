import sys, pickle; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
O = pickle.load(open(WORK + '/rev_subsets.pkl', 'rb')); S = O["SUB"]
OOF = ROOT + "/results/oof"
def load(n): d = pd.read_csv(f"{OOF}/{n}.csv", dtype={"case_id": str}).set_index("case_id").loc[CID]; return d[["p0", "p1", "p2"]].values
REEVAL = {"mg": load("lr_mc"), "us": load("lr_sig"), "early": load("lr_concat"), "stack": load("stack2")}
rows, prs = [], []
for sub in ["full", "deconf", "deconf_2mg", "no_birads6", "deconf_no6", "meanonly", "fixedcount", "fixedcount_mean"]:
    m = S["full"] if sub in ("meanonly", "fixedcount", "fixedcount_mean") else S[sub]
    BS = boots(m); R = O[sub]
    for k in ["stack", "early", "us", "mg"]:
        Q = R[k]; lo, hi = ci(lambda ix: macro(Y[ix], Q[ix]), BS)
        r = dict(set=sub, n=int(m.sum()), counts=str(np.bincount(Y[m], minlength=3).tolist()), model=k, macro=macro(Y[m], Q[m]), lo=lo, hi=hi,
                 **{c: roc_auc_score(Y[m] == j, Q[m, j]) for j, c in enumerate(["routine", "indet", "pos"])})
        if sub in ("deconf", "deconf_2mg", "no_birads6", "deconf_no6"): r["reevaluated"] = macro(Y[m], REEVAL[k][m])
        rows.append(r)
    ps = []
    for b in ["us", "mg", "early"]:
        (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], R["stack"][ix]), lambda ix: macro(Y[ix], R[b][ix]), BS)
        ps.append(dict(set=sub, comparison=f"stack vs {b}", delta=macro(Y[m], R["stack"][m]) - macro(Y[m], R[b][m]), lo=lo, hi=hi, p=p))
    for (lo, hi), j in [(None, None)] * 0: pass
    adj = holm([x["p"] for x in ps]); [x.update(p_holm=a) for x, a in zip(ps, adj)]; prs += ps
    # MG vs US per class in this set
    for j, c in enumerate(["indet", "pos"], start=1):
        (lo, hi), p, _ = paired(lambda ix: roc_auc_score(Y[ix] == j, R["us"][ix, j]), lambda ix: roc_auc_score(Y[ix] == j, R["mg"][ix, j]), BS)
        prs.append(dict(set=sub, comparison=f"US vs MG, {c} class", delta=roc_auc_score(Y[m] == j, R["us"][m, j]) - roc_auc_score(Y[m] == j, R["mg"][m, j]), lo=lo, hi=hi, p=p))
A = pd.DataFrame(rows); Bp = pd.DataFrame(prs)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(A.round(3).to_string()); print(Bp.round(3).to_string())
pickle.dump(dict(table=A, pairs=Bp), open(WORK + '/rev_subsets_summary.pkl', 'wb'))
for sub in ["deconf", "full", "no_birads6"]:
    print(sub, "C mg", pd.Series(O[sub]["C"]["mg"]).value_counts().to_dict(), "us", pd.Series(O[sub]["C"]["us"]).value_counts().to_dict(), "early", pd.Series(O[sub]["C"]["early"]).value_counts().to_dict())
