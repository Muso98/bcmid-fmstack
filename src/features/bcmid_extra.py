"""
BCMID v5 — extra frozen features in one pass over the images (each image is read and preprocessed once):
  MG : Mammo-CLIP on 4 overlapping zoomed tiles (2x2 grid, 60% size)      -> tok_mc_tiles.npz   (n, 4, 2048)
       DINOv2-L (812x490, CLS||mean-patch)                                -> tok_dino_mg.npz    (n, 2048)
       BiomedCLIP (224, joint space)                                      -> tok_bmc_mg.npz     (n, 512)
  US : MedSigLIP on the horizontally flipped image (TTA)                  -> tok_sig_us_flip.npz(n, 1152)
       DINOv2-L (448 padded, CLS||mean-patch)                             -> tok_dino_us.npz    (n, 2048)
       BiomedCLIP (224 padded)                                            -> tok_bmc_us.npz     (n, 512)
Every encoder is optional: if one fails to load, the others still run.
"""
import os, sys, re, glob, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, cv2
sys.argv += ["--bs", "4"]
import bcmid_fm as fm                       # reuses read_gray, needs_invert, load_mammoclip, SigLipEnc, us_fov_crop
args, DEV = fm.args, fm.DEV
HALF = torch.float16 if DEV == "cuda" else torch.float32
IMN_M, IMN_S = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
CLIP_M, CLIP_S = np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711])

def mg_crop(path, side):
    """Same as fm.prep_mg up to (and including) breast crop + flip; returns float [0,1] at native resolution."""
    img = fm.read_gray(path)
    if img is None: return None
    if fm.needs_invert(img): img = 1 - img
    m = img.copy(); ph, pw = max(2, img.shape[0] // 50), max(2, img.shape[1] // 50)
    m[:ph] = 0; m[-ph:] = 0; m[:, :pw] = 0; m[:, -pw:] = 0
    u8m = (m * 255).astype(np.uint8)
    thr, _ = cv2.threshold(u8m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (u8m > max(thr * 0.5, 10)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); x, y, w, h = st[k, :4]; img = img[y:y + h, x:x + w]
    if side == "R": img = img[:, ::-1]
    return np.ascontiguousarray(img)

def mc_norm(img):
    img = cv2.resize(img, (fm.MG_W, fm.MG_H), interpolation=cv2.INTER_AREA)
    img = (img - img.min()) / max(img.max() - img.min(), 1e-6)
    return ((img - fm.MG_MEAN) / fm.MG_STD).astype(np.float32)[None]

def tiles(img, frac=0.6):
    H, W = img.shape; th, tw = int(H * frac), int(W * frac); out = []
    for y in (0, H - th):
        for x in (0, W - tw):
            out.append(img[y:y + th, x:x + tw])
    return out

def rgb(img, size_hw, mean, std, pad=False):
    h, w = size_hw
    if pad:                                   # keep aspect, zero-pad to square
        s = min(h / img.shape[0], w / img.shape[1])
        r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        out = np.zeros((h, w), np.float32); y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
        out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    else:
        out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    x = np.repeat(out[None], 3, 0)
    return ((x - mean[:, None, None]) / std[:, None, None]).astype(np.float32)

# ---------------------------------------------------------------- encoders (each optional)
class Dino(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov2-large", dtype=HALF).eval()
    def forward(self, x):
        h = self.m(pixel_values=x.to(HALF)).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float()

class BiomedCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        import open_clip
        self.m, _ = open_clip.create_model_from_pretrained("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        self.m = self.m.eval()
    def forward(self, x):
        return self.m.encode_image(x.float()).float()

class Tiny(nn.Module):                          # --dummy 1 offline smoke test
    def __init__(self, d): super().__init__(); self.c = nn.Sequential(nn.Conv2d(3, d, 7, 8), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x): return self.c(x[:, :3] if x.shape[1] >= 3 else x.repeat(1, 3, 1, 1))

def load(name, fn):
    try:
        e = fn().to(DEV).eval(); print("loaded", name, flush=True); return e
    except Exception as ex:
        print(f"!! {name} could not be loaded ({type(ex).__name__}: {str(ex)[:200]}) — skipped", flush=True); return None

@torch.no_grad()
def run(enc, arr):
    return enc(torch.from_numpy(np.stack(arr)).to(DEV)).float().cpu().numpy()

def items_for(sub):
    root = fm.find_root(); out = []
    for f in sorted(glob.glob(os.path.join(root, "*", sub, "*.png"))):
        m = re.search(r"_([LR])_", os.path.basename(f) + "_")
        out.append((f.split(os.sep)[-3], f, m.group(1) if m else "?"))
    return out

def save(name, meta, rows):
    if not rows: return
    np.savez(os.path.join(args.work, f"tok_{name}.npz"), case_ids=np.array([m[0] for m in meta]),
             files=np.array([m[1] for m in meta]), emb=np.stack(rows).astype(np.float32))
    print(f"saved tok_{name}.npz {np.stack(rows).shape}", flush=True)

def main():
    fm.ensure_cases_csv(); dummy = args.dummy
    # ---------------- MG
    mc = fm.load_mammoclip().to(DEV).eval() if not dummy else Tiny(2048).to(DEV)
    dino = (load("dinov2-large", Dino) if not dummy else Tiny(2048).to(DEV))
    bmc = (load("BiomedCLIP", BiomedCLIP) if not dummy else Tiny(512).to(DEV))
    R = {"mc_tiles": [], "dino_mg": [], "bmc_mg": []}; meta = []
    items = items_for("Mammogram"); print("[mg]", len(items), "images", flush=True)
    for i, (cid, path, side) in enumerate(items):
        img = mg_crop(path, side)
        if img is None: print("SKIP", path); continue
        meta.append((cid, os.path.basename(path)))
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            R["mc_tiles"].append(run(mc, [mc_norm(t) for t in tiles(img)]))            # 4 x 2048
        if dino is not None: R["dino_mg"].append(run(dino, [rgb(img, (812, 490), IMN_M, IMN_S)])[0])
        if bmc is not None: R["bmc_mg"].append(run(bmc, [rgb(img, (224, 224), CLIP_M, CLIP_S)])[0])
        if i % 100 == 0: print(f"  mg {i}/{len(items)}", flush=True)
    for k, v in R.items(): save(k, meta, v)
    del mc; torch.cuda.empty_cache() if DEV == "cuda" else None
    # ---------------- US
    args.us_fm = "medsiglip"
    sig = load("MedSigLIP", fm.SigLipEnc) if not dummy else Tiny(1152).to(DEV)
    R = {"sig_us_flip": [], "dino_us": [], "bmc_us": []}; meta = []
    items = items_for("Ultrasound"); print("[us]", len(items), "images", flush=True)
    for i, (cid, path, side) in enumerate(items):
        img = fm.read_gray(path)
        if img is None: print("SKIP", path); continue
        meta.append((cid, os.path.basename(path)))
        if sig is not None:
            S = getattr(sig, "size", 448)
            R["sig_us_flip"].append(run(sig, [rgb(np.ascontiguousarray(img[:, ::-1]), (S, S), np.array([.5] * 3), np.array([.5] * 3), pad=True)])[0])
        if dino is not None: R["dino_us"].append(run(dino, [rgb(img, (448, 448), IMN_M, IMN_S, pad=True)])[0])
        if bmc is not None: R["bmc_us"].append(run(bmc, [rgb(img, (224, 224), CLIP_M, CLIP_S, pad=True)])[0])
        if i % 200 == 0: print(f"  us {i}/{len(items)}", flush=True)
    for k, v in R.items(): save(k, meta, v)

if __name__ == "__main__":
    main()
