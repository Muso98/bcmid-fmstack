import sys, pickle; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
c, f, e = tok(WORK + '/tok/tok_fm_mg.npz'); XMG = pool(c, e)
c, f, e = tok(WORK + '/tok/tok_fm_us_fov.npz'); XF = pool(c, e)
ALL = np.ones(len(Y), bool)
fa = base_folds(XMG, ALL, Y); fb = base_folds(XF, ALL, Y)
R = dict(us=oof(fb, len(Y))[0], mg=oof(fa, len(Y))[0], stack=stack([fa, fb], Y)[0]); BS = boots()
O0 = pickle.load(open(WORK + '/rev_subsets.pkl', 'rb'))["full"]; UC = pickle.load(open(WORK + '/rev_usclean.pkl', 'rb'))["OUT"][("medsiglip_clean", "full")]
for k in ["us", "stack"]:
    print(k, "fov", round(macro(Y, R[k]), 3), "indet", round(roc_auc_score(Y == 1, R[k][:, 1]), 3))
    for nm, A_, B_ in [("fov-orig", R[k], O0[k]), ("clean-fov", UC[k], R[k])]:
        (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], A_[ix]), lambda ix: macro(Y[ix], B_[ix]), BS); print("  ", nm, round(macro(Y, A_) - macro(Y, B_), 3), round(lo, 3), round(hi, 3), round(p, 3))
(lo, hi), p, _ = paired(lambda ix: roc_auc_score(Y[ix] == 1, R["us"][ix, 1]), lambda ix: roc_auc_score(Y[ix] == 1, R["mg"][ix, 1]), BS)
print("fov US-MG indet", round(roc_auc_score(Y == 1, R["us"][:, 1]) - roc_auc_score(Y == 1, R["mg"][:, 1]), 3), round(lo, 3), round(hi, 3), round(p, 3))
pickle.dump(R, open(WORK + '/rev_fov.pkl', 'wb'))
