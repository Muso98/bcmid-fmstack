"""
Frozen foundation-model embeddings for BCMID.
  MG: Mammo-CLIP EfficientNet-B5 image encoder (Ghosh et al., MICCAI 2024; HF: shawn24/Mammo-CLIP)
  US: MedSigLIP-448 vision encoder (Google HAI-DEF; HF: google/medsiglip-448, gated -> needs HF_TOKEN)
      fallback (ungated): --us_fm siglip  -> google/siglip-so400m-patch14-384

Encoders are frozen and never see labels, so embeddings are extracted once for all images (no fold leakage).
Per case, image embeddings are aggregated as [mean, max] per modality and saved to emb_fm_{mg,us}.npz.
Then run, e.g.:
  python bcmid_baseline.py --stage fuse --emb_source fm --modalities us    --seeds 0 1 2
  python bcmid_baseline.py --stage fuse --emb_source fm --modalities mg    --seeds 0 1 2
  python bcmid_baseline.py --stage fuse --emb_source fm --modalities mg,us --fusion concat --seeds 0 1 2

Kaggle: Internet ON. For MedSigLIP: accept terms at https://huggingface.co/google/medsiglip-448,
add a Kaggle secret named HF_TOKEN (Add-ons -> Secrets), and attach it to the notebook.
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data_root", default="/kaggle/input")
p.add_argument("--work", default="/kaggle/working")
p.add_argument("--modalities", default="mg,us")
p.add_argument("--us_fm", choices=["medsiglip", "siglip"], default="medsiglip")
p.add_argument("--mg_ckpt", default="")  # local path; empty -> download from HF
p.add_argument("--bs", type=int, default=8)
p.add_argument("--us_crop", choices=["none", "fov"], default="none")  # fov = crop ultrasound field of view (drop UI/text margins)
p.add_argument("--dummy", type=int, default=0)  # 1 = random weights, for offline smoke tests only
args = p.parse_known_args()[0]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MG_H, MG_W, MG_MEAN, MG_STD = 1520, 912, 0.3089279, 0.25053555408335154  # Mammo-CLIP pre_train_b5_clip.yaml

def hf_token():
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None

def find_root():
    hits = glob.glob(os.path.join(args.data_root, "**", "Mammogram"), recursive=True)
    if not hits:
        raise SystemExit("Mammogram papkasi topilmadi: " + args.data_root)
    return os.path.dirname(os.path.dirname(hits[0]))

def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        try:
            from PIL import Image
            im = Image.open(path)
            img = np.array(im.convert("I;16") if im.mode.startswith("I") else im.convert("L"))
        except Exception:
            return None
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)

# ---------------------------------------------------------------- MG: Mammo-CLIP
def gem(x, p=3, eps=1e-6):
    return F.avg_pool2d(x.clamp(min=eps).pow(p), (x.size(-2), x.size(-1))).pow(1.0 / p).flatten(1)

class MammoClipEnc(nn.Module):
    """Mirrors breastclip.model.modules.image_encoder.EfficientNet_Mammo (keys: model.*, fc.*)."""
    def __init__(self):
        super().__init__()
        import timm
        m = timm.create_model("tf_efficientnet_b5_ns", pretrained=False, in_chans=1)
        m.classifier = nn.Identity()
        self.model, self.fc, self.out_dim = m, nn.Linear(m.num_features, 1), m.num_features

    def forward(self, x):
        return gem(self.model.forward_features(x))

class MammoClipEncLM(nn.Module):
    """Mammo-CLIP B5 as released on HF: custom lukemelas-style EfficientNet-B5 (keys _conv_stem/_bn0/_blocks/_conv_head/_bn1),
    3-channel input, features = AdaptiveAvgPool(extract_features(x)) -> 2048 (breastclip/model/modules/efficientnet_custom.py)."""
    in_ch = 3
    def __init__(self):
        super().__init__()
        from efficientnet_pytorch import EfficientNet
        self.model = EfficientNet.from_name("efficientnet-b5")
        self.out_dim = 2048

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return F.adaptive_avg_pool2d(self.model.extract_features(x), 1).flatten(1)

def load_mammoclip():
    enc = MammoClipEnc()
    if args.dummy:
        return enc
    path = args.mg_ckpt
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("shawn24/Mammo-CLIP", "Pre-trained-checkpoints/b5-model-best-epoch-7.tar")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    keys = list(ck.keys())
    print("checkpoint: %d tensors; sample keys: %s" % (len(keys), keys[:6]))
    # find the prefix in front of the timm backbone keys, e.g. 'module.image_encoder.model.'
    lm = [k for k in keys if k.endswith("_conv_stem.weight") and "text" not in k]
    if lm:  # lukemelas-style checkpoint (the public HF release)
        prefix = lm[0][: -len("_conv_stem.weight")]
        enc = MammoClipEncLM(); target = enc.model.state_dict()
        sd = {k[len(prefix):]: v for k, v in ck.items() if k.startswith(prefix) and k[len(prefix):] in target}
        bad = [k for k in sd if sd[k].shape != target[k].shape]
        if bad:
            raise SystemExit(f"shakl mos emas: {[(k, tuple(sd[k].shape), tuple(target[k].shape)) for k in bad[:5]]}")
        res = enc.model.load_state_dict(sd, strict=False)
        miss = [k for k in res.missing_keys if not k.startswith("_fc")]
        if miss:
            raise SystemExit(f"Mammo-CLIP (lukemelas) to'liq yuklanmadi, {len(miss)} ta kalit yo'q: {miss[:5]}")
        print(f"Mammo-CLIP (lukemelas B5) loaded: {len(sd)}/{len(target)} tensors (missing only: {res.missing_keys})")
        return enc
    stem = [k for k in keys if k.endswith("conv_stem.weight") and "text" not in k]
    if not stem:
        raise SystemExit("conv_stem.weight topilmadi. Kalitlar: " + str([k for k in keys if "image" in k][:20]))
    prefix = stem[0][: -len("conv_stem.weight")]
    print("backbone prefix:", repr(prefix))
    target = enc.model.state_dict()
    sd = {k[len(prefix):]: v for k, v in ck.items() if k.startswith(prefix) and k[len(prefix):] in target}
    bad = [k for k in sd if sd[k].shape != target[k].shape]
    if bad:
        raise SystemExit(f"shakl mos emas: {[(k, tuple(sd[k].shape), tuple(target[k].shape)) for k in bad[:5]]}")
    res = enc.model.load_state_dict(sd, strict=False)
    miss = [k for k in res.missing_keys if not k.startswith("classifier")]
    if miss:
        raise SystemExit(f"Mammo-CLIP og'irliklari to'liq yuklanmadi, {len(miss)} ta kalit yo'q: {miss[:5]}")
    print(f"Mammo-CLIP loaded: {len(sd)}/{len(target)} backbone tensors")
    return enc

def needs_invert(img):
    """True if the mammogram background is bright (inverted polarity). Uses the histogram mode, which is
    the large uniform background; robust to black frames/labels at the border (scanner A in BCMID)."""
    h, _ = np.histogram(img, bins=20, range=(0, 1))
    return (np.argmax(h) + 0.5) / 20 > 0.5

def prep_mg(path, side):
    img = read_gray(path)
    if img is None:
        return None
    if needs_invert(img):
        img = 1 - img
    m = img.copy(); ph, pw = max(2, img.shape[0] // 50), max(2, img.shape[1] // 50)
    m[:ph] = 0; m[-ph:] = 0; m[:, :pw] = 0; m[:, -pw:] = 0          # drop frame strips that turn bright after inversion
    u8m = (m * 255).astype(np.uint8)
    thr, _ = cv2.threshold(u8m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (u8m > max(thr * 0.5, 10)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); x, y, w, h = stats[k, :4]
        img = img[y:y + h, x:x + w]
    if side == "R":
        img = img[:, ::-1]
    img = cv2.resize(np.ascontiguousarray(img), (MG_W, MG_H), interpolation=cv2.INTER_AREA)
    img = (img - img.min()) / max(img.max() - img.min(), 1e-6)          # as in Mammo-CLIP dataset
    return ((img - MG_MEAN) / MG_STD).astype(np.float32)[None]

# ---------------------------------------------------------------- US: MedSigLIP / SigLIP
class SigLipEnc(nn.Module):
    def __init__(self):
        super().__init__()
        name = "google/medsiglip-448" if args.us_fm == "medsiglip" else "google/siglip-so400m-patch14-384"
        self.size = 448 if args.us_fm == "medsiglip" else 384
        if args.dummy:
            self.net = nn.Sequential(nn.Conv2d(3, 16, 7, 4), nn.AdaptiveAvgPool2d(1), nn.Flatten()); self.out_dim = 16
            self.hf = None; return
        from transformers import AutoModel
        tok = hf_token()
        if args.us_fm == "medsiglip" and not tok:
            raise SystemExit("MedSigLIP gated: HF_TOKEN kerak (Kaggle Secrets). Yoki --us_fm siglip ishlating.")
        self.hf = AutoModel.from_pretrained(name, token=tok, dtype=torch.float16 if DEV == "cuda" else torch.float32)
        self.out_dim = self.hf.config.vision_config.hidden_size
        print("loaded", name, "dim", self.out_dim)

    def forward(self, x):  # x: B x 3 x S x S in [-1, 1]
        if self.hf is None:
            return self.net(x)
        o = self.hf.get_image_features(pixel_values=x.to(self.hf.dtype))
        if not torch.is_tensor(o):  # newer transformers return a ModelOutput
            o = o.pooler_output if getattr(o, "pooler_output", None) is not None else o[0]
            if o.dim() == 3:
                o = o[:, 0]
        return o.float()

def us_fov_crop(img):
    """Largest bright connected region = ultrasound field of view; removes scale bars, UI text and side panels."""
    h, w = img.shape
    m = (img > 0.06).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return img
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    x, y, bw, bh, area = st[k]
    return img if area < 0.1 * h * w else img[y:y + bh, x:x + bw]

def prep_us(path, S):
    img = read_gray(path)
    if img is None:
        return None
    if args.us_crop == "fov":
        img = us_fov_crop(img)
    h, w = img.shape; s = S / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S), np.float32)
    y0, x0 = (S - img.shape[0]) // 2, (S - img.shape[1]) // 2
    out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    out = (out - 0.5) / 0.5                                               # SigLIP normalization
    return np.repeat(out[None], 3, 0)

# ---------------------------------------------------------------- run
@torch.no_grad()
def embed_all(enc, items, prep):
    enc = enc.to(DEV).eval()
    feats, keep, batch, meta = [], [], [], []
    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).to(DEV)
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            feats.append(enc(x).float().cpu())
        keep.extend(meta); batch.clear(); meta.clear()
    for i, (case_id, path, side) in enumerate(items):
        a = prep(path, side)
        if a is None:
            print("SKIP:", path); continue
        batch.append(a); meta.append((case_id, os.path.basename(path)))
        if len(batch) == args.bs:
            flush()
        if i % 200 == 0:
            print(f"  {i}/{len(items)}", flush=True)
    flush()
    return keep, torch.cat(feats).numpy()

def aggregate(case_ids, F_, all_cases):
    df = pd.DataFrame(F_); df["case_id"] = case_ids
    g = df.groupby("case_id")
    agg = np.concatenate([g.mean().values, g.max().values], 1)
    m = dict(zip(g.mean().index, agg))
    zero = np.zeros(agg.shape[1], np.float32)
    ids = np.array(all_cases)
    return ids, np.stack([m.get(c, zero) for c in ids]).astype(np.float32)

def ensure_cases_csv():
    out = os.path.join(args.work, "cases.csv")
    if os.path.exists(out):
        return out
    tsv = glob.glob(os.path.join(args.data_root, "**", "BCMID_annotations.tsv"), recursive=True)
    if not tsv:
        raise SystemExit("BCMID_annotations.tsv topilmadi")
    ann = pd.read_csv(tsv[0], sep="\t", dtype=str)
    ann.columns = [c.strip() for c in ann.columns]
    ann = ann.rename(columns={"Patient ID": "case_id", "BI-RADS Label": "birads"})
    ann["case_id"] = ann["case_id"].str.strip()
    grp = lambda c: (re.match(r"^(\d+y\d{2})\d*$", c).group(1) if re.match(r"^(\d+y\d{2})\d*$", c) else c)
    ann["group"] = ann.case_id.map(grp)
    os.makedirs(args.work, exist_ok=True)
    ann[["case_id", "birads", "group"]].to_csv(out, index=False)
    print("cases.csv yaratildi:", len(ann))
    return out

def main():
    root = find_root()
    cases = pd.read_csv(ensure_cases_csv(), dtype={"case_id": str}).case_id.tolist()
    files = sorted(glob.glob(os.path.join(root, "*", "*", "*.png")))
    for mod in args.modalities.split(","):
        sub = "Mammogram" if mod == "mg" else "Ultrasound"
        items = []
        for f in files:
            parts = f.split(os.sep)
            if parts[-2] != sub:
                continue
            m = re.search(r"_([LR])_", os.path.basename(f) + "_")
            items.append((parts[-3], f, m.group(1) if m else "?"))
        print(f"[{mod}] {len(items)} images")
        if mod == "mg":
            enc, prep = load_mammoclip(), prep_mg
        else:
            enc = SigLipEnc(); prep = lambda pth, side, S=enc.size: prep_us(pth, S)
        meta, F_ = embed_all(enc, items, prep)
        ids_img = [m[0] for m in meta]
        sfx = "_fov" if (mod == "us" and args.us_crop == "fov") else ""
        np.savez(os.path.join(args.work, f"tok_fm_{mod}{sfx}.npz"), case_ids=np.array(ids_img),
                 files=np.array([m[1] for m in meta]), emb=F_.astype(np.float32))   # per-image tokens
        ids, E = aggregate(ids_img, F_, cases)
        out = os.path.join(args.work, f"emb_fm_{mod}{sfx}.npz")
        np.savez(out, ids=ids, emb=E)
        print(f"[{mod}] saved {out}: {E.shape} (per-image dim {F_.shape[1]}, cases w/o images: {(np.abs(E).sum(1) == 0).sum()})")
        del enc; torch.cuda.empty_cache() if DEV == "cuda" else None

if __name__ == "__main__":
    main()
