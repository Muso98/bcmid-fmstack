"""Statistics for the LoRA-adapted encoders (notebooks/bcmid_lora.ipynb) against the frozen-encoder models on the same folds.
Same patient-cluster bootstrap (2000 resamples, seed 0) as bcmid_final_stats.py; secondary family of 4 comparisons, Holm-corrected."""
import os, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, recall_score
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "results", "oof"); OUT = os.path.join(ROOT, "results", "tables", "lora"); os.makedirs(OUT, exist_ok=True)
K = ["stack2", "lr_concat", "lr_mc", "lr_sig", "lora_fusion", "lora_mg", "lora_us"]
D = {k: pd.read_csv(f"{F}/{k}.csv", dtype={"case_id": str}).set_index("case_id") for k in K}
cid = D["stack2"].index.values; y = D["stack2"].y.values.astype(int)
P = {k: D[k].loc[cid, ["p0", "p1", "p2"]].values for k in K}
assert all((D[k].loc[cid, "y"].values.astype(int) == y).all() for k in K)
groups = np.array([str(int(re.match(r"^(\d+)y", c).group(1))) for c in cid]); ug = np.unique(groups); gidx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.default_rng(0); BOOT = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000)]
macro = lambda y, P: np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
def ci(fn):
    v = [fn(ix) for ix in BOOT]; return np.percentile(v, [2.5, 97.5])
rows = []
for k in K:
    yh = P[k].argmax(1); lo, hi = ci(lambda ix: macro(y[ix], P[k][ix]))
    rows.append(dict(model=k, macro=macro(y, P[k]), lo=lo, hi=hi, routine=roc_auc_score(y == 0, P[k][:, 0]), indet=roc_auc_score(y == 1, P[k][:, 1]),
                     pos=roc_auc_score(y == 2, P[k][:, 2]), bal_acc=balanced_accuracy_score(y, yh), macro_f1=f1_score(y, yh, average="macro"),
                     pos_recall=recall_score(y, yh, labels=[2], average=None)[0]))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/lora_metrics.csv", index=False); print(T.round(3).to_string(index=False))
fam = [("stack2", "lora_fusion"), ("lr_concat", "lora_fusion"), ("lr_sig", "lora_us"), ("lr_mc", "lora_mg")]
pr = []
for a, b in fam:
    d = np.array([macro(y[ix], P[a][ix]) - macro(y[ix], P[b][ix]) for ix in BOOT])
    p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / len(BOOT))
    pr.append(dict(a=a, b=b, delta=macro(y, P[a]) - macro(y, P[b]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=p))
C = pd.DataFrame(pr).sort_values("p"); m = len(C); adj = np.maximum.accumulate([min(1, (m - i) * p) for i, p in enumerate(C.p)]); C["p_holm"] = adj
C.sort_index().to_csv(f"{OUT}/lora_comparisons.csv", index=False); print(C.sort_index().round(4).to_string(index=False))
L = pd.read_csv(os.path.join(ROOT, "results", "oof", "per_seed", "lora_preds.csv"), dtype={"case_id": str}); L = L[L.role == "test"]
ps = {r: [macro(g.y.values, g[["p0", "p1", "p2"]].values) for _, g in L[L.run == r].groupby("seed")] for r in ("fusion", "mg", "us")}
fd = {r: [macro(g.y.values, g[["p0", "p1", "p2"]].values) for _, g in L[L.run == r].groupby(["seed", "fold"])] for r in ("fusion", "mg", "us")}
S = pd.DataFrame([dict(run=r, seed0=ps[r][0], seed1=ps[r][1], seed2=ps[r][2], fold_mean=np.mean(fd[r]), fold_sd=np.std(fd[r]), fold_min=min(fd[r]), fold_max=max(fd[r])) for r in ps])
S.to_csv(f"{OUT}/lora_dispersion.csv", index=False); print(S.round(3).to_string(index=False))
