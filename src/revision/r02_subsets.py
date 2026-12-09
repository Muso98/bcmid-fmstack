"""Retraining with the full nested protocol inside subsets (de-confounded, joint de-confounded, no BI-RADS 6) and
count-invariant representations. Frozen-encoder models only (MG LR, US LR, early fusion, FM-Stack)."""
import sys, time, pickle, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
T = time.time()
c, f, e = tok(WORK + '/tok/tok_fm_mg.npz'); MGI = (c, f, e)
c, f, e = tok(WORK + '/tok/tok_fm_us.npz'); USI = (c, f, e)
XMG, XUS = pool(*MGI[::2]), pool(*USI[::2])
ALL = np.ones(len(Y), bool)
SUB = {"full": ALL,
       "deconf": (META.scB.values == 0) & (META.year.values <= 2020),
       "deconf_2mg": (META.scB.values == 0) & (META.year.values <= 2020) & (CNT.n_mg_images.values == 2),
       "no_birads6": BIRADS != 6,
       "deconf_no6": (META.scB.values == 0) & (META.year.values <= 2020) & (BIRADS != 6)}
for k, m in SUB.items(): print(k, m.sum(), np.bincount(Y[m], minlength=3), flush=True)
def run_set(XA, XB, mask, tag):
    fa = base_folds(XA, mask, Y); fb = base_folds(XB, mask, Y); fe = early(XA, XB, mask, Y)
    Pa, Pas = oof(fa, len(Y)); Pb, Pbs = oof(fb, len(Y)); Pe, Pes = oof(fe, len(Y)); Ps, Pss = stack([fa, fb], Y)
    print(tag, f"{time.time()-T:.0f}s", flush=True)
    return dict(mg=Pa, us=Pb, early=Pe, stack=Ps, seeds=dict(mg=Pas, us=Pbs, early=Pes, stack=Pss),
                C=dict(mg=[d["C"] for d in fa.values()], us=[d["C"] for d in fb.values()], early=[d["C"] for d in fe.values()]))
OUT = {}
for k in ["deconf", "deconf_2mg", "no_birads6", "deconf_no6"]:
    OUT[k] = run_set(XMG, XUS, SUB[k], k)
OUT["full"] = run_set(XMG, XUS, ALL, "full")
# count-invariant representations on the full cohort
OUT["meanonly"] = run_set(pool(*MGI[::2], how="mean"), pool(*USI[::2], how="mean"), ALL, "meanonly")
rng = np.random.default_rng(0)
mgfiles = MGI[1]
def pick_mg(cid_, ix):           # one breast (CC + MLO) per case: the side is chosen at random when both were imaged
    sides = np.array(["L" if "_L_" in mgfiles[i] else ("R" if "_R_" in mgfiles[i] else "?") for i in ix])
    us_ = [s for s in ("L", "R") if (sides == s).any()]
    if not us_: return ix[:2]
    s = us_[rng.integers(len(us_))]; return ix[sides == s][:2]
def pick_us(cid_, ix):           # two ultrasound frames per case (all frames if fewer)
    return ix if len(ix) <= 2 else rng.choice(ix, 2, replace=False)
XMG2 = pool(*MGI[::2], how="meanmax", select=pick_mg); XUS2 = pool(*USI[::2], how="meanmax", select=pick_us)
OUT["fixedcount"] = run_set(XMG2, XUS2, ALL, "fixedcount")
OUT["fixedcount_mean"] = run_set(pool(*MGI[::2], how="mean", select=lambda c_, ix: pick_mg(c_, ix)), pool(*USI[::2], how="mean", select=lambda c_, ix: pick_us(c_, ix)), ALL, "fixedcount_mean")
OUT["SUB"] = {k: v for k, v in SUB.items()}
pickle.dump(OUT, open(WORK + '/rev_subsets.pkl', 'wb')); print("done", time.time() - T)
