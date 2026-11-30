"""DINOv2-L embeddings of KAU-BCMD mammograms (same preprocessing as BCMID: polarity, Otsu crop, flip R->L, 812x490)."""
import os, re, glob, numpy as np, torch
import bcmid_extra as ex
root = next((d for d in glob.glob("/kaggle/input/**/", recursive=True) if "king-abdulaziz" in d.lower()), None)
files = sorted(glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True) + glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
print("[kau] root", root, "images", len(files), flush=True)
enc = ex.Dino().to(ex.DEV).eval(); ids, E = [], []
for i, f in enumerate(files):
    top = os.path.relpath(f, root).split(os.sep)[0]
    m = re.search(r"_([LR])\.(jpg|png)$", os.path.basename(f).replace(" ", ""), re.I)
    img = ex.mg_crop(f, m.group(1).upper() if m else "?")
    if img is None: print("SKIP", f); continue
    E.append(ex.run(enc, [ex.rgb(img, (812, 490), ex.IMN_M, ex.IMN_S)])[0]); ids.append(f"{top}|{os.path.basename(f)}")
    if i % 200 == 0: print(f"  {i}/{len(files)}", flush=True)
np.savez("/kaggle/working/ext_kau_dino.npz", ids=np.array(ids), emb=np.stack(E).astype(np.float32))
print("saved", np.stack(E).shape)
