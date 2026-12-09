import sys, pickle; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
L = lambda n: pickle.load(open(f'{WORK}/cache5/{n}.pkl', 'rb'))['folds']
def st(names):
    return stack([L(n) for n in names], Y)[0]
ref = st(['mc', 'sig']); BS = boots()
rows = []
for lab, names in [("FM-Stack (Mammo-CLIP + MedSigLIP)", ['mc', 'sig']),
                   ("MG tiles at higher resolution", ['mc_tiles', 'sig']), ("MG full image and tiles", ['mc_all', 'sig']),
                   ("US test-time flipping", ['mc', 'sig_tta']),
                   ("+ DINOv2 MG (FM-Stack+)", ['mc', 'sig', 'dino_mg']), ("+ BiomedCLIP MG", ['mc', 'sig', 'bmc_mg']),
                   ("+ DINOv2 US", ['mc', 'sig', 'dino_us']), ("+ BiomedCLIP US", ['mc', 'sig', 'bmc_us']),
                   ("All six encoders", ['mc', 'sig', 'dino_mg', 'bmc_mg', 'dino_us', 'bmc_us']),
                   ("External training data, weight 0.5", ['mc+ext0.5', 'sig+ext0.5']), ("External training data, weight 1.0", ['mc+ext1.0', 'sig+ext1.0']),
                   ("MG skin and background markers masked", ['mc_skin', 'sig']), ("MG all bright objects masked", ['mc_masked', 'sig'])]:
    Q = st(names); lo, hi = ci(lambda ix: macro(Y[ix], Q[ix]), BS)
    if names == ['mc', 'sig']: d = ""
    else:
        (dl, dh), p, _ = paired(lambda ix: macro(Y[ix], Q[ix]), lambda ix: macro(Y[ix], ref[ix]), BS)
        dv = macro(Y, Q) - macro(Y, ref); d = f"{'+' if dv >= 0 else '−'}{abs(dv):.3f} ({dl:.3f} to {dh:.3f})".replace("-", "−")
    rows.append([lab, f"{macro(Y, Q):.3f} ({lo:.3f}–{hi:.3f})", f"{roc_auc_score(Y == 1, Q[:, 1]):.3f}", f"{roc_auc_score(Y == 2, Q[:, 2]):.3f}", d])
    print(rows[-1], flush=True)
pickle.dump(rows, open(WORK + '/rev_ablations.pkl', 'wb'))
