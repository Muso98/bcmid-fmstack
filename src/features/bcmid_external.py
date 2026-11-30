"""
External-test embedding extraction (frozen encoders, same preprocessing as BCMID).
  KAU-BCMD (Kaggle: asmaasaad/king-abdulaziz-university-mammogram-dataset) -> Mammo-CLIP per-image embeddings
  BUS-BRA (Zenodo, open)                                                      -> MedSigLIP per-image embeddings
Outputs (in --work): ext_kau_mg.npz (paths, emb, label_folder), ext_busbra_us.npz (paths, emb) + BUS-BRA csv files.
Labels/aggregation are done offline from these files.
"""
import argparse, glob, io, json, os, re, sys, zipfile, urllib.request
import numpy as np, torch
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:]]
import bcmid_fm as fm

q = argparse.ArgumentParser()
q.add_argument("--work", default="/kaggle/working")
q.add_argument("--kau_root", default="")
q.add_argument("--busbra_dir", default="")       # already-extracted BUS-BRA folder (skips download)
q.add_argument("--do", default="kau,busbra")
q.add_argument("--bs", type=int, default=8)
q.add_argument("--dummy", type=int, default=0)
a = q.parse_known_args()[0]
fm.args.dummy = a.dummy; fm.args.bs = a.bs; fm.args.us_fm = "medsiglip"

def kau():
    root = a.kau_root or next((d for d in glob.glob("/kaggle/input/**/", recursive=True)
                               if "king-abdulaziz" in d.lower()), None)
    files = sorted(glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True) + glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
    print(f"[kau] root={root} images={len(files)}")
    items = []
    for f in files:
        top = os.path.relpath(f, root).split(os.sep)[0]
        m = re.search(r"_([LR])\.(jpg|png)$", os.path.basename(f).replace(" ", ""), re.I)
        items.append((f"{top}|{os.path.basename(f)}", f, m.group(1).upper() if m else "?"))
    enc = fm.load_mammoclip()
    ids, E = fm.embed_all(enc, items, fm.prep_mg)
    np.savez(os.path.join(a.work, "ext_kau_mg.npz"), ids=np.array(ids), emb=E.astype(np.float32))
    print(f"[kau] saved {E.shape}")
    del enc; torch.cuda.empty_cache() if fm.DEV == "cuda" else None

def busbra_download():
    dst = os.path.join(a.work, "busbra"); os.makedirs(dst, exist_ok=True)
    files = None
    for api in ["https://zenodo.org/api/records/7730709/versions/latest", "https://zenodo.org/api/records/7730708/versions/latest"]:
        try:
            rec = json.load(urllib.request.urlopen(api, timeout=60))
            files = [(f["key"], f["links"]["self"]) for f in rec["files"]]
            print("[busbra] record", rec.get("id"), "version", rec.get("metadata", {}).get("version")); break
        except Exception as e:
            print("[busbra] API failed:", api, e)
    if not files:  # v1.0 direct link (md5 94395b21049c12fd8973554ac93f1977)
        files = [("BUSBRA.zip", "https://zenodo.org/records/7730709/files/BUSBRA.zip?download=1")]
    for name, url in files:
        out = os.path.join(dst, name); print("  downloading", name)
        urllib.request.urlretrieve(url, out)
        if name.lower().endswith(".zip"):
            zipfile.ZipFile(out).extractall(dst); os.remove(out)
    return dst

def busbra():
    d = a.busbra_dir or busbra_download()
    imgs = sorted(p for p in glob.glob(os.path.join(d, "**", "*.png"), recursive=True) + glob.glob(os.path.join(d, "**", "*.jpg"), recursive=True)
                  if "mask" not in p.lower())
    csvs = glob.glob(os.path.join(d, "**", "*.csv"), recursive=True) + glob.glob(os.path.join(d, "**", "*.xlsx"), recursive=True)
    print(f"[busbra] images={len(imgs)} tables={csvs}")
    for c in csvs:
        os.system(f'cp "{c}" "{a.work}/"')
    enc = fm.SigLipEnc(); S = enc.size
    items = [(os.path.basename(p), p, "?") for p in imgs]
    ids, E = fm.embed_all(enc, items, lambda pth, side: fm.prep_us(pth, S))
    np.savez(os.path.join(a.work, "ext_busbra_us.npz"), ids=np.array(ids), emb=E.astype(np.float32))
    print(f"[busbra] saved {E.shape}")

if __name__ == "__main__":
    os.makedirs(a.work, exist_ok=True)
    if "kau" in a.do: kau()
    if "busbra" in a.do: busbra()
