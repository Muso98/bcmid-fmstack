"""Full-depth LoRA (seed 0 only) versus top-layer LoRA and FM-Stack on the same seed-0 folds. Same patient-cluster bootstrap."""
import os, re, pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); WORK = os.environ.get("BCMID_WORK", os.path.join(ROOT, "work"))
OUT = os.path.join(ROOT, "results", "tables", "lora")
B = {n: pickle.load(open(f"{WORK}/cache5/{n}.pkl", "rb")) for n in ("mc", "sig")}; y_c = B["mc"]["y"]
import sys, importlib.util
spec = importlib.util.spec_from_file_location("bb", os.path.join(ROOT, "src", "models", "bcmid_baseline.py")); sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]
bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb); order = bb.load_cases().case_id.astype(str).values
P0 = np.zeros((len(y_c), 3))
for f in range(5):                                   # FM-Stack, seed 0 only
    d = [B[n]["folds"][(0, f)] for n in ("mc", "sig")]; tr, te = d[0]["tr"], d[0]["te"]
    Z = np.log(np.hstack([x["Z"] for x in d]) + 1e-6); Zt = np.log(np.hstack([x["Zt"] for x in d]) + 1e-6)
    P0[te] = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Z, y_c[tr]).predict_proba(Zt)
S = pd.DataFrame(P0, columns=["p0", "p1", "p2"], index=order).assign(y=y_c)
def seed0(fn, run="fusion"):
    d = pd.read_csv(os.path.join(ROOT, "results", "oof", "per_seed", fn), dtype={"case_id": str}); d = d[(d.role == "test") & (d.seed == 0) & (d.run == run)]
    return d.set_index("case_id").loc[order, ["p0", "p1", "p2"]].values
P = {"fmstack_s0": P0, "lora_top_s0": seed0("lora_preds.csv"), "lora_full_s0": seed0("lora_full_preds.csv")}
y = y_c
macro = lambda y, P: np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
groups = np.array([str(int(re.match(r"^(\d+)y", c).group(1))) for c in order]); ug = np.unique(groups); gidx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.default_rng(0); BOOT = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000)]
rows = [dict(model=k, macro=macro(y, p), lo=np.percentile([macro(y[ix], p[ix]) for ix in BOOT], 2.5), hi=np.percentile([macro(y[ix], p[ix]) for ix in BOOT], 97.5),
             **{f"auc{j}": roc_auc_score(y == j, p[:, j]) for j in range(3)}) for k, p in P.items()]
T = pd.DataFrame(rows); print(T.round(3).to_string(index=False)); T.to_csv(f"{OUT}/lora_full_metrics.csv", index=False)
cmp = []
for a, b in (("fmstack_s0", "lora_full_s0"), ("lora_top_s0", "lora_full_s0")):
    d = np.array([macro(y[ix], P[a][ix]) - macro(y[ix], P[b][ix]) for ix in BOOT]); pv = max(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / 2000)
    cmp.append(dict(a=a, b=b, delta=macro(y, P[a]) - macro(y, P[b]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=pv))
C = pd.DataFrame(cmp); print(C.round(4).to_string(index=False)); C.to_csv(f"{OUT}/lora_full_comparisons.csv", index=False)
