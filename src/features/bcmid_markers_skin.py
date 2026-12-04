"""
BCMID — do radiopaque skin/scar markers drive the MG model?
Detects metal markers on every MG crop (skin BBs, scar wires, clips, laterality letters), inpaints them, and re-extracts
frozen Mammo-CLIP embeddings with exactly the same pipeline (bcmid_fm.embed_all). FM-Stack is then re-run offline with
these embeddings in place of the original MG embeddings.

Detection (on the 1520x912 crop scaled to [0,1], before Mammo-CLIP normalisation):
  hysteresis components (seed >= 0.90, grown within >= 0.80), area 25-8000 px, at least 0.25 brighter than a 3-px ring,
  lying on the skin line or in the background (ring mean < 0.45): skin BBs, scar wires, laterality letters, labels.
  Objects inside the breast are left untouched, because saturated calcifications cannot be told apart from clips.
  mask dilated by 2 px and filled by Telea inpainting.
Outputs (/kaggle/working): tok_fm_mg_skinmasked.npz, marker_stats.csv, marker_qc_*.jpg, results_markers.zip
"""
import os, sys, glob, re, json, time, numpy as np, pandas as pd, cv2, torch
sys.argv = [sys.argv[0], "--modalities", "mg", "--work", "/kaggle/working"]
sys.path.insert(0, "/kaggle/working")
import bcmid_fm as fm

def detect_markers(img, hi=0.90, lo=0.80, amin=25, amax=8000, contrast=0.25):
    seed = img >= hi
    n, lab, st, _ = cv2.connectedComponentsWithStats((img >= lo).astype(np.uint8), connectivity=8)
    keep = np.unique(lab[seed]); keep = keep[keep > 0]
    out = np.zeros(img.shape, np.uint8); comps = []
    for k in keep:
        a = int(st[k, cv2.CC_STAT_AREA])
        if a < amin or a > amax:
            continue
        comp = lab == k
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~comp
        rm = float(img[ring].mean()); sat = float((img[comp] >= 0.97).mean())
        if img[comp].mean() - rm < contrast:
            continue
        if rm >= 0.45:                       # inside the breast: calcifications look the same -> keep (skin-line/background only)
            continue
        out[comp] = 1; x, y, w, h = st[k, :4]
        comps.append(dict(x=int(x), y=int(y), w=int(w), h=int(h), area=a, sat=round(sat, 3), ring=round(rm, 3),
                          kind="skin" if rm < 0.45 else "internal"))
    return cv2.dilate(out, np.ones((5, 5), np.uint8)), comps

STATS, QC = [], []
def prep_mg_masked(path, side):
    """identical to bcmid_fm.prep_mg, plus marker inpainting after resizing"""
    img = fm.read_gray(path)
    if img is None:
        return None
    if fm.needs_invert(img):
        img = 1 - img
    m = img.copy(); ph, pw = max(2, img.shape[0] // 50), max(2, img.shape[1] // 50)
    m[:ph] = 0; m[-ph:] = 0; m[:, :pw] = 0; m[:, -pw:] = 0
    u8m = (m * 255).astype(np.uint8)
    thr, _ = cv2.threshold(u8m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (u8m > max(thr * 0.5, 10)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); x, y, w, h = stats[k, :4]
        img = img[y:y + h, x:x + w]
    if side == "R":
        img = img[:, ::-1]
    img = cv2.resize(np.ascontiguousarray(img), (fm.MG_W, fm.MG_H), interpolation=cv2.INTER_AREA)
    img = (img - img.min()) / max(img.max() - img.min(), 1e-6)
    mk, comps = detect_markers(img.astype(np.float32))
    STATS.append(dict(file=os.path.basename(path), case_id=path.split(os.sep)[-3], n_markers=len(comps),
                      n_skin=sum(c["kind"] == "skin" for c in comps), n_internal=sum(c["kind"] == "internal" for c in comps),
                      masked_px=int(mk.sum()), comps=json.dumps(comps)))
    if mk.any():
        u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        filled = cv2.inpaint(u8, mk, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
        if len(QC) < 400:
            v = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR); v[mk > 0] = (0, 0, 255)
            w_ = cv2.cvtColor((filled * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            t = cv2.resize(np.hstack([v, w_]), (304, 253)); cv2.putText(t, os.path.basename(path)[:22], (3, 12), 0, 0.35, (0, 255, 255), 1)
            QC.append(t)
        img = filled
    return ((img - fm.MG_MEAN) / fm.MG_STD).astype(np.float32)[None]

T0 = time.time()
root = fm.find_root(); files = sorted(glob.glob(os.path.join(root, "*", "*", "*.png")))
items = []
for f in files:
    parts = f.split(os.sep)
    if parts[-2] == "Mammogram":
        m = re.search(r"_([LR])_", os.path.basename(f) + "_"); items.append((parts[-3], f, m.group(1) if m else "?"))
print(len(items), "MG images")
enc = fm.load_mammoclip()
meta, F_ = fm.embed_all(enc, items, prep_mg_masked)
np.savez("/kaggle/working/tok_fm_mg_skinmasked.npz", case_ids=np.array([m[0] for m in meta]),
         files=np.array([m[1] for m in meta]), emb=F_.astype(np.float32))
S = pd.DataFrame(STATS); S.to_csv("/kaggle/working/marker_stats_skin.csv", index=False)
print(f"images with >=1 marker: {(S.n_markers > 0).mean():.1%}  (skin {(S.n_skin > 0).mean():.1%}, internal {(S.n_internal > 0).mean():.1%})")
for p in range(0, len(QC), 40):
    tiles = QC[p:p + 40]; tiles += [np.zeros_like(QC[0])] * (40 - len(tiles))
    cv2.imwrite(f"/kaggle/working/skin_qc_{p // 40:02d}.jpg", np.vstack([np.hstack(tiles[r:r + 5]) for r in range(0, 40, 5)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"done {time.time() - T0:.0f}s")
