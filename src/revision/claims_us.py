import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import ROOT, WORK, KAGGLE, OUT
import pickle, json, os
T = pickle.load(open(WORK + '/rev_usclean.pkl', 'rb')); D = T["T"]; R = T["R"]
def g(enc, s, m): return D[(D.encoder == enc) & (D.set == s) & (D.model == m)].iloc[0]
f3 = lambda x: f"{x:.3f}"; num = lambda x: f"{x:.3f}".replace("-", "−")
def pv(p): return "p < 0.001" if p < 0.001 else (f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}")
def dd(r): return f"{'+' if r.macro >= 0 else '−'}{abs(r.macro):.3f} ({num(r.lo)} to {num(r.hi)}, {pv(r.p)})"
def dt(r): return f"{'+' if r.macro >= 0 else '−'}{abs(r.macro):.3f}, 95% CI {num(r.lo)} to {num(r.hi)}, {pv(r.p)}"
C = json.load(open(OUT + '/claims_c.json')) if os.path.exists(OUT + '/claims_c.json') else {}
bc = R["by_class_case"]; bf = R["by_class_frame"]
C["us_overlay_prevalence"] = (f"Callipers were detected inside the scan area in {R['frame_calliper']:.0%} of US frames and burned-in text in {R['frame_text']:.0%}. "
    f"At least one frame with callipers was present in {bc['calliper'][0]:.0%} of routine, {bc['calliper'][1]:.0%} of indeterminate and {bc['calliper'][2]:.0%} "
    f"of positive cases, so callipers mark a case as one in which a finding was measured.")
cl = lambda m: g("medsiglip_clean", "full", m); cd = lambda m: g("medsiglip_clean", "deconf", m)
C["us_clean_result"] = (f"Cropping the frames to the scan area, which removes side panels, measurement boxes and body markers, lowered US only from 0.789 to 0.760 "
    f"(Δ −0.030, 95% CI −0.054 to −0.007), and inpainting the callipers and text inside the scan area lowered it further to {f3(cl('us').macro)} (total Δ "
    f"{dt(g('clean minus original', 'full', 'us'))}). FM-Stack changed from 0.852 to 0.835 and {f3(cl('stack').macro)} (total Δ {dt(g('clean minus original', 'full', 'stack'))}). "
    f"The US advantage over MG for the indeterminate class fell from +0.179 to +0.113 (0.002 to 0.218) with cropping and to {dt(cl('US-MG indet')).replace(', 95% CI', ' (95% CI').replace(', p', ', p', 1)}) with inpainting, "
    f"so part of this advantage in the full cohort was carried by annotations. In the de-confounded subset it remained with cleaned frames ({dt(cd('US-MG indet'))}). "
    f"With cleaned US frames retrained inside the de-confounded subset, FM-Stack reached {f3(cd('stack').macro)} ({cd('stack').lo:.3f}–{cd('stack').hi:.3f}), early fusion "
    f"{f3(cd('early').macro)} and US only {f3(cd('us').macro)}, which is our most shortcut-controlled estimate.")
u = lambda s, m: g("usfm", s, m)
C["usfm_result"] = (f"The ultrasound-specific USFM encoder performed below MedSigLIP (US only {f3(u('full', 'us').macro)} versus 0.789, FM-Stack {f3(u('full', 'stack').macro)} "
    f"versus 0.852), and with cleaned frames it reached {f3(g('usfm_clean', 'full', 'us').macro)} and {f3(g('usfm_clean', 'full', 'stack').macro)}. In the de-confounded "
    f"subset, FM-Stack with USFM reached {f3(u('deconf', 'stack').macro)} and did not exceed USFM alone ({f3(u('deconf', 'us').macro)}).")
C["us_overlay_discussion"] = ("Removing US callipers and text lowered the US model and reduced its indeterminate-class advantage in the full cohort, which shows that "
    "annotations made during the examination carry label information.")
C["us_overlay_limitation"] = ("US overlay detection missed some region-of-interest boxes and arrow markers, and inpainting callipers on a lesion margin may also remove "
    "some lesion information,")
C["gradcam_overlay_note"] = "The second US frame of an indeterminate case in Fig. S5 likewise has a hotspot on burned-in text."
C["us_clean_rows"] = [[f"Cleaned US frames^b^ (332, 63)", f"{f3(cl('stack').macro)} ({cl('stack').lo:.3f}–{cl('stack').hi:.3f})", f"{f3(cl('early').macro)} ({cl('early').lo:.3f}–{cl('early').hi:.3f})",
                       f"{f3(cl('us').macro)} ({cl('us').lo:.3f}–{cl('us').hi:.3f})", "0.746 (0.697–0.793)", dd(cl('stack-us')).split(', p')[0] + ")"],
                      [f"Cleaned US, system A, ≤2020 (270, 28)", f"{f3(cd('stack').macro)} ({cd('stack').lo:.3f}–{cd('stack').hi:.3f})", f"{f3(cd('early').macro)} ({cd('early').lo:.3f}–{cd('early').hi:.3f})",
                       f"{f3(cd('us').macro)} ({cd('us').lo:.3f}–{cd('us').hi:.3f})", "0.618 (0.550–0.685)", dd(cd('stack-us')).split(', p')[0] + ")"]]
C["us_clean_foot"] = "^b^ US frames cropped to the scan area with callipers and burned-in text inpainted, MedSigLIP embeddings re-extracted."
C["abstract_clean"] = f"{f3(cd('stack').macro)}"
json.dump(C, open(OUT + '/claims_c.json', 'w'), indent=1, ensure_ascii=False)
for k, v in C.items(): print(k, ":", v if isinstance(v, str) else v)
