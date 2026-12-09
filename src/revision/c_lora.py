"""LoRA grid: per outer fold choose the single-modality configuration with the best inner-validation macro AUROC (including the
original r8/lr1e-4 run), then evaluate tuned LoRA MG/US and tuned LoRA-Stack. Full-depth LoRA over three seeds."""
import sys, glob, zipfile, io, pickle, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
from sklearn.linear_model import LogisticRegression
P = [pd.read_csv(ROOT + '/results/oof/per_seed/lora_preds.csv', dtype={'case_id': str}).assign(cfg='r8_lr1e-4')]
for z in glob.glob(KAGGLE + '/*results_lora_grid*.zip'):
    Z = zipfile.ZipFile(z)
    for n in Z.namelist():
        if n.startswith('lora_preds_') and n.endswith('.csv'):
            P.append(pd.read_csv(io.BytesIO(Z.read(n)), dtype={'case_id': str}).assign(cfg=n[len('lora_preds_'):-4]))
L = pd.concat(P); L = L[L.run.isin(["mg", "us"])]
print(L.groupby(['cfg', 'run']).apply(lambda g: g[['seed', 'fold']].drop_duplicates().shape[0]))
idx = {c: i for i, c in enumerate(CID)}
sel = []
for (run, s, f), g in L.groupby(['run', 'seed', 'fold']):
    best = None
    for cfg, h in g.groupby('cfg'):
        v = h[h.role == 'inner_val']; sc = macro(v.y.values.astype(int), v[['p0', 'p1', 'p2']].values)
        if best is None or sc > best[1]: best = (cfg, sc)
    sel.append(dict(run=run, seed=s, fold=f, cfg=best[0], val=best[1]))
SEL = pd.DataFrame(sel); print(SEL.groupby(['run', 'cfg']).size())
T = pd.concat([L[(L.run == r.run) & (L.seed == r.seed) & (L.fold == r.fold) & (L.cfg == r.cfg)] for r in SEL.itertuples()])
def pooled(run):
    Ps = []
    for s in range(3):
        Q = np.full((len(Y), 3), np.nan); g = T[(T.run == run) & (T.seed == s) & (T.role == 'test')]; Q[[idx[c] for c in g.case_id]] = g[['p0', 'p1', 'p2']].values; Ps.append(Q)
    return np.nanmean(Ps, 0)
R = {}; BS = boots()
for run in ["mg", "us"]:
    Q = pooled(run); lo, hi = ci(lambda ix: macro(Y[ix], Q[ix]), BS); R[f"tuned_{run}"] = dict(macro=macro(Y, Q), lo=lo, hi=hi, **{c: roc_auc_score(Y == j, Q[:, j]) for j, c in enumerate(["routine", "indet", "pos"])})
    for cfg in L.cfg.unique():
        g = L[(L.run == run) & (L.cfg == cfg) & (L.role == 'test')]
        if g[['seed', 'fold']].drop_duplicates().shape[0] < 15: continue
        Pc = g.groupby('case_id')[['p0', 'p1', 'p2']].mean().reindex(CID).values; R[f"{cfg}_{run}"] = macro(Y, Pc)
# tuned LoRA-Stack (meta on inner validation predictions of the selected configs)
Ps = []
for s in range(3):
    Q = np.full((len(Y), 3), np.nan)
    for f in range(5):
        g = T[(T.seed == s) & (T.fold == f)]
        def blk(role):
            a = g[(g.run == 'mg') & (g.role == role)].set_index('case_id'); b = g[(g.run == 'us') & (g.role == role)].set_index('case_id'); ids = a.index.intersection(b.index)
            return ids, np.hstack([a.loc[ids, ['p0', 'p1', 'p2']].values, b.loc[ids, ['p0', 'p1', 'p2']].values]), a.loc[ids, 'y'].values.astype(int)
        ti, Zt, _ = blk('test'); vi, Zv, yv = blk('inner_val')
        m = LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced').fit(np.log(Zv + 1e-6), yv); Q[[idx[c] for c in ti]] = m.predict_proba(np.log(Zt + 1e-6))
    Ps.append(Q)
LST = np.nanmean(Ps, 0); lo, hi = ci(lambda ix: macro(Y[ix], LST[ix]), BS)
R["tuned_lorastack"] = dict(macro=macro(Y, LST), lo=lo, hi=hi, **{c: roc_auc_score(Y == j, LST[:, j]) for j, c in enumerate(["routine", "indet", "pos"])})
FI = pickle.load(open(WORK + '/rev_lorastack.pkl', 'rb'))['FI']
(lo, hi), p, _ = paired(lambda ix: macro(Y[ix], FI[ix]), lambda ix: macro(Y[ix], LST[ix]), BS); R["fs_iv_minus_tuned_ls"] = dict(delta=macro(Y, FI) - macro(Y, LST), lo=lo, hi=hi, p=p)
PU = pd.read_csv(ROOT + '/results/oof/lr_sig.csv', dtype={'case_id': str}).set_index('case_id').loc[CID][['p0', 'p1', 'p2']].values
PM = pd.read_csv(ROOT + '/results/oof/lr_mc.csv', dtype={'case_id': str}).set_index('case_id').loc[CID][['p0', 'p1', 'p2']].values
for run, Pf in [("us", PU), ("mg", PM)]:
    Q = pooled(run); (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], Q[ix]), lambda ix: macro(Y[ix], Pf[ix]), BS); R[f"tuned_{run}_minus_frozen"] = dict(delta=macro(Y, Q) - macro(Y, Pf), lo=lo, hi=hi, p=p)
R["selection_counts"] = {f"{a}|{b}": int(v) for (a, b), v in SEL.groupby(["run", "cfg"]).size().items()}
# full-depth: seeds 0 (existing) + 1, 2
F0 = pd.read_csv(ROOT + '/results/oof/per_seed/lora_full_preds.csv', dtype={'case_id': str})
Fs = [F0]
for z in glob.glob(KAGGLE + '/*results_lora_full_s12*.zip'):
    Z = zipfile.ZipFile(z); Fs.append(pd.read_csv(io.BytesIO(Z.read('lora_full_preds.csv')), dtype={'case_id': str}))
for t in glob.glob(KAGGLE + '/*lora_full_preds*.txt'): Fs.append(pd.read_csv(t, dtype={'case_id': str}))
F_ = pd.concat(Fs).drop_duplicates(['run', 'seed', 'fold', 'role', 'case_id']); F_ = F_[(F_.role == 'test') & (F_.run == 'fusion')]
R["full_depth_partial"] = {int(s): sorted(g.fold.unique().tolist()) for s, g in F_.groupby('seed') if g.fold.nunique() < 5}
F_ = F_[F_.seed.isin([s for s, g in F_.groupby('seed') if g.fold.nunique() == 5])]
R["full_depth_seeds"] = sorted(F_.seed.unique().tolist())
R["full_depth_per_seed"] = {int(s): macro(Y, g.set_index('case_id').reindex(CID)[['p0', 'p1', 'p2']].values) for s, g in F_.groupby('seed')}
Pf = F_.groupby('case_id')[['p0', 'p1', 'p2']].mean().reindex(CID).values
if not np.isnan(Pf).any():
    lo, hi = ci(lambda ix: macro(Y[ix], Pf[ix]), BS); R["full_depth"] = dict(macro=macro(Y, Pf), lo=lo, hi=hi, indet=roc_auc_score(Y == 1, Pf[:, 1]))
    LJ = pd.read_csv(ROOT + '/results/oof/lora_fusion.csv', dtype={'case_id': str}).set_index('case_id').loc[CID][['p0', 'p1', 'p2']].values
    PS = pd.read_csv(ROOT + '/results/oof/stack2.csv', dtype={'case_id': str}).set_index('case_id').loc[CID][['p0', 'p1', 'p2']].values
    for nm, Q in [("full_minus_top", LJ), ("stack_minus_full", None)]:
        if Q is None: (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], PS[ix]), lambda ix: macro(Y[ix], Pf[ix]), BS); R[nm] = dict(delta=macro(Y, PS) - macro(Y, Pf), lo=lo, hi=hi, p=p)
        else: (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], Pf[ix]), lambda ix: macro(Y[ix], Q[ix]), BS); R[nm] = dict(delta=macro(Y, Pf) - macro(Y, Q), lo=lo, hi=hi, p=p)
print(json.dumps(R, indent=1, default=str)); pickle.dump(dict(R=R, LST=LST, Pfull=Pf), open(WORK + '/rev_lora_c.pkl', 'wb'))
