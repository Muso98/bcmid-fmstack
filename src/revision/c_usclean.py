"""US overlay analysis: prevalence of callipers/text per class, retraining with cleaned US embeddings (MedSigLIP) and with USFM."""
import sys, glob, zipfile, io, pickle, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
z = sorted(glob.glob(KAGGLE + '/*results_us_clean*.zip'))[-1]; Z = zipfile.ZipFile(z)
os_ = __import__('os'); os_.makedirs(WORK + '/usc', exist_ok=True)
for n in Z.namelist(): open(WORK + '/usc/' + n, 'wb').write(Z.read(n))
S = pd.read_csv(WORK + '/usc/us_overlay_stats.csv', dtype={'case_id': str})
S['calliper'] = ((S.colour_px + S.cross_px) >= 150).astype(int); S['text'] = (S.text_px >= 30).astype(int); S['any'] = ((S.calliper + S.text) > 0).astype(int)
lab = dict(zip(CID, Y)); S['y'] = S.case_id.map(lab)
R = {'frames': len(S), 'frame_any': S['any'].mean(), 'frame_calliper': S.calliper.mean(), 'frame_text': S.text.mean(),
     'by_class_frame': S.groupby('y')[['calliper', 'text', 'any']].mean().round(3).to_dict(),
     'by_class_case': S.groupby(['case_id'])[['calliper', 'text', 'any']].max().join(pd.Series(lab, name='y')).groupby('y').mean().round(3).to_dict()}
c, f, e = tok(WORK + '/tok/tok_fm_mg.npz'); XMG = pool(c, e)
c, f, e = tok(WORK + '/tok/tok_fm_us.npz'); XUS = pool(c, e)
c, f, e = tok(WORK + '/usc/tok_fm_us_clean.npz'); XUSc = pool(c, e)
c, f, e = tok(WORK + '/usc/tok_usfm_us.npz'); XUF = pool(c, e)
c, f, e = tok(WORK + '/usc/tok_usfm_us_clean.npz'); XUFc = pool(c, e)
ALL = np.ones(len(Y), bool); DEC = (META.scB.values == 0) & (META.year.values <= 2020)
def runset(XA, XB, m):
    fa = base_folds(XA, m, Y); fb = base_folds(XB, m, Y); fe = early(XA, XB, m, Y)
    return dict(mg=oof(fa, len(Y))[0], us=oof(fb, len(Y))[0], early=oof(fe, len(Y))[0], stack=stack([fa, fb], Y)[0])
OUT = {}
for nm, XU in [("medsiglip_clean", XUSc), ("usfm", XUF), ("usfm_clean", XUFc)]:
    for sn, m in [("full", ALL), ("deconf", DEC)]:
        OUT[(nm, sn)] = runset(XMG, XU, m); print(nm, sn, {k: round(macro(Y[m], v[m]), 3) for k, v in OUT[(nm, sn)].items()}, flush=True)
# count-invariant + clean
OUT[("medsiglip_clean_meanonly", "full")] = runset(pool(*tok(WORK + '/tok/tok_fm_mg.npz')[::2], how="mean"), pool(*tok(WORK + '/usc/tok_fm_us_clean.npz')[::2], how="mean"), ALL)
rows = []
O0 = pickle.load(open(WORK + '/rev_subsets.pkl', 'rb'))
for (nm, sn), Rr in list(OUT.items()) + [(("medsiglip", "full"), O0["full"]), (("medsiglip", "deconf"), O0["deconf"])]:
    m = ALL if sn == "full" else DEC; BS = boots(m)
    for k in ["stack", "early", "us"]:
        lo, hi = ci(lambda ix: macro(Y[ix], Rr[k][ix]), BS)
        rows.append(dict(encoder=nm, set=sn, model=k, macro=macro(Y[m], Rr[k][m]), lo=lo, hi=hi, indet=roc_auc_score(Y[m] == 1, Rr[k][m, 1]), pos=roc_auc_score(Y[m] == 2, Rr[k][m, 2])))
    (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], Rr["stack"][ix]), lambda ix: macro(Y[ix], Rr["us"][ix]), BS)
    rows.append(dict(encoder=nm, set=sn, model="stack-us", macro=macro(Y[m], Rr["stack"][m]) - macro(Y[m], Rr["us"][m]), lo=lo, hi=hi, p=p))
    (lo, hi), p, _ = paired(lambda ix: roc_auc_score(Y[ix] == 1, Rr["us"][ix, 1]), lambda ix: roc_auc_score(Y[ix] == 1, Rr["mg"][ix, 1]), BS)
    rows.append(dict(encoder=nm, set=sn, model="US-MG indet", macro=roc_auc_score(Y[m] == 1, Rr["us"][m, 1]) - roc_auc_score(Y[m] == 1, Rr["mg"][m, 1]), lo=lo, hi=hi, p=p))
# paired original vs clean (US only and stack), full cohort
BS = boots()
for k in ["us", "stack"]:
    (lo, hi), p, _ = paired(lambda ix: macro(Y[ix], OUT[("medsiglip_clean", "full")][k][ix]), lambda ix: macro(Y[ix], O0["full"][k][ix]), BS)
    rows.append(dict(encoder="clean minus original", set="full", model=k, macro=macro(Y, OUT[("medsiglip_clean", "full")][k]) - macro(Y, O0["full"][k]), lo=lo, hi=hi, p=p))
T = pd.DataFrame(rows); pd.set_option("display.width", 220); print(T.round(3).to_string()); print(json.dumps(R, indent=1, default=str))
pickle.dump(dict(T=T, R=R, OUT=OUT), open(WORK + '/rev_usclean.pkl', 'wb'))
