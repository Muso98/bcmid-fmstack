"""
BCMID multimodal (MG + US) BI-RADS baseline.
Protocol matches Nouman & Haraguchi 2026 (BioMedInformatics 6(5):74) for comparability:
  3 classes: {1,2}=routine(0), {0,3}=indeterminate(1), {4,5,6}=positive(2)
  patient-grouped stratified 5-fold CV, 3 seeds, macro AUROC.

Usage (Kaggle, Internet ON, GPU ON):
  python bcmid_baseline.py --stage cache
  python bcmid_baseline.py --stage train --modalities mg,us --fusion mean
  python bcmid_baseline.py --stage train --modalities us      # US-only baseline
  python bcmid_baseline.py --stage train --modalities mg      # MG-only baseline

Two-stage (memory-friendly) late fusion:
  python bcmid_baseline.py --stage train --modalities us --seeds 0   # saves emb_us_s0_f*.npz
  python bcmid_baseline.py --stage train --modalities mg --seeds 0   # saves emb_mg_s0_f*.npz
  python bcmid_baseline.py --stage fuse  --modalities mg,us --fusion mean   --seeds 0
  python bcmid_baseline.py --stage fuse  --modalities mg,us --fusion concat --seeds 0

Frozen foundation-model embeddings (after: python bcmid_fm.py):
  python bcmid_baseline.py --stage fuse --emb_source fm --modalities us --seeds 0 1 2
  python bcmid_baseline.py --stage fuse --emb_source fm --modalities mg,us --fusion concat --seeds 0 1 2
"""
import argparse, glob, json, os, random, re
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, recall_score

p = argparse.ArgumentParser()
p.add_argument("--stage", choices=["cache", "train", "fuse"], required=True)
p.add_argument("--data_root", default="/kaggle/input")
p.add_argument("--work", default="/kaggle/working")
p.add_argument("--modalities", default="mg,us")
p.add_argument("--fusion", choices=["mean", "concat", "iia"], default="mean")  # iia: MDL-IIA-style intra/inter-modality attention, joint end-to-end
p.add_argument("--label_scheme", choices=["nouman", "no6"], default="nouman")
p.add_argument("--mg_size", type=int, nargs=2, default=[1024, 512])  # H, W
p.add_argument("--us_size", type=int, default=384)
p.add_argument("--mg_backbone", default="efficientnet_b2.ra_in1k")
p.add_argument("--us_backbone", default="convnext_tiny.fb_in22k")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--bs", type=int, default=2)
p.add_argument("--accum", type=int, default=4)  # effective batch = bs*accum cases
p.add_argument("--grad_ckpt", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--max_mg", type=int, default=4)
p.add_argument("--max_us", type=int, default=6)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--folds", type=int, default=5)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--pretrained", type=int, default=1)
p.add_argument("--save_emb", type=int, default=1)  # unimodal runs: save per-fold embeddings
p.add_argument("--mod_dropout", type=float, default=0.2)  # fuse stage: randomly drop a modality
p.add_argument("--eval_drop", choices=["none", "mg", "us", "all"], default="none")  # all = evaluate both/no-MG/no-US from one training  # fuse: hide one modality at test time
p.add_argument("--emb_source", choices=["cnn", "fm"], default="cnn")  # fuse: per-fold fine-tuned CNN embs, or frozen FM embs (bcmid_fm.py)
args = p.parse_args()
CACHE = os.path.join(args.work, "cache")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- index + cache
def find_root():
    hits = glob.glob(os.path.join(args.data_root, "**", "Mammogram"), recursive=True)
    if not hits:
        raise SystemExit("Mammogram papkasi topilmadi: " + args.data_root)
    return os.path.dirname(os.path.dirname(hits[0]))

def find_tsv():
    hits = glob.glob(os.path.join(args.data_root, "**", "BCMID_annotations.tsv"), recursive=True)
    if not hits:
        raise SystemExit("BCMID_annotations.tsv topilmadi")
    return hits[0]

def patient_group(case_id):
    # patient number before 'y' (leading zeros ignored): '01566y211' and '01566y21' -> '1566';
    # '1000y16' and '1000y17' -> '1000' (revisits in different years). 332 cases -> 323 patients (9 with two cases).
    m = re.match(r"^(\d+)y", case_id)
    return str(int(m.group(1))) if m else case_id

BAD_FILES = []

def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:  # fallback: PIL handles some PNG variants / mislabeled formats
        try:
            from PIL import Image
            im = Image.open(path)
            img = np.array(im.convert("I;16") if im.mode.startswith("I") else im.convert("L"))
        except Exception:
            return None
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [0.5, 99.5])
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return img

def needs_invert(img):
    """True if the mammogram background is bright (inverted polarity). Uses the histogram mode, which is
    the large uniform background; robust to black frames/labels at the border (scanner A in BCMID)."""
    h, _ = np.histogram(img, bins=20, range=(0, 1))
    return (np.argmax(h) + 0.5) / 20 > 0.5

def prep_mg(path, H, W, side):
    img = read_gray(path)
    if img is None:
        return None
    # polarity: background (image border) must be dark
    if needs_invert(img):
        img = 1 - img
    # crop to breast bounding box
    m = img.copy(); ph, pw = max(2, img.shape[0] // 50), max(2, img.shape[1] // 50)
    m[:ph] = 0; m[-ph:] = 0; m[:, :pw] = 0; m[:, -pw:] = 0          # drop frame strips that turn bright after inversion
    u8m = (m * 255).astype(np.uint8)
    thr, _ = cv2.threshold(u8m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (u8m > max(thr * 0.5, 10)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h = stats[k, :4]
        img = img[y:y + h, x:x + w]
    # flip so the breast always faces left
    if side == "R":
        img = img[:, ::-1]
    u8 = (img * 255).astype(np.uint8)
    u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    return cv2.resize(u8, (W, H), interpolation=cv2.INTER_AREA)

def prep_us(path, S):
    img = read_gray(path)
    if img is None:
        return None
    u8 = (img * 255).astype(np.uint8)
    h, w = u8.shape
    s = S / max(h, w)
    u8 = cv2.resize(u8, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S), np.uint8)
    out[: u8.shape[0], : u8.shape[1]] = u8
    return out

def stage_cache():
    root, tsv = find_root(), find_tsv()
    ann = pd.read_csv(tsv, sep="\t", dtype=str)
    ann.columns = [c.strip() for c in ann.columns]
    ann = ann.rename(columns={"Patient ID": "case_id", "BI-RADS Label": "birads"})
    ann["case_id"] = ann["case_id"].str.strip()
    os.makedirs(CACHE, exist_ok=True)
    rows = []
    H, W = args.mg_size
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "*.png"))):
        case_id, mod = f.split(os.sep)[-3], f.split(os.sep)[-2]
        name = os.path.basename(f)[:-4]
        if mod == "Mammogram":
            m = re.search(r"_([LR])_(CC|MLO)_", name + "_")
            side, view = (m.group(1), m.group(2)) if m else ("?", "?")
            img = prep_mg(f, H, W, side)
            modality = "mg"
        elif mod == "Ultrasound":
            m = re.search(r"_US_([LR])_", name + "_")
            side, view = (m.group(1) if m else "?"), "US"
            img = prep_us(f, args.us_size)
            modality = "us"
        else:
            continue
        if img is None:
            BAD_FILES.append(f); print("SKIP (o'qib bo'lmadi):", f, os.path.getsize(f), "bytes"); continue
        out = os.path.join(CACHE, f"{name}.png")
        cv2.imwrite(out, img)
        rows.append(dict(case_id=case_id, modality=modality, side=side, view=view, path=out))
    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(args.work, "image_index.csv"), index=False)
    cases = ann[["case_id", "birads"]].copy()
    cases["group"] = cases["case_id"].map(patient_group)
    cnt = idx.groupby(["case_id", "modality"]).size().unstack(fill_value=0)
    cases = cases.merge(cnt, left_on="case_id", right_index=True, how="left").fillna(0)
    cases.to_csv(os.path.join(args.work, "cases.csv"), index=False)
    print(f"{len(idx)} images cached, {len(cases)} cases")
    print(cases[["mg", "us"]].describe().T)
    print("cases w/o MG:", (cases.mg == 0).sum(), " w/o US:", (cases.us == 0).sum())
    print("o'qib bo'lmagan fayllar:", len(BAD_FILES))
    pd.Series(BAD_FILES, dtype=str).to_csv(os.path.join(args.work, "bad_files.csv"), index=False)

# ---------------------------------------------------------------- data
def map_label(b):
    b = int(b)
    if args.label_scheme == "no6" and b == 6:
        return -1
    return {1: 0, 2: 0, 0: 1, 3: 1, 4: 2, 5: 2, 6: 2}[b]

class CaseDS(torch.utils.data.Dataset):
    def __init__(self, cases, idx, train):
        self.cases, self.train = cases.reset_index(drop=True), train
        self.by = {k: g for k, g in idx.groupby("case_id")}
        self.mods = args.modalities.split(",")

    def __len__(self):
        return len(self.cases)

    def _load(self, paths, kmax, mod):
        paths = list(paths)
        if self.train:
            random.shuffle(paths)
        paths = paths[:kmax]
        ims = []
        for pth in paths:
            im = cv2.imread(pth, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            if self.train:
                if mod == "us" and random.random() < 0.5:
                    im = im[:, ::-1]
                if mod == "mg" and random.random() < 0.5:
                    im = im[::-1, :]
                a = random.uniform(0.85, 1.15)
                im = np.clip((im - 0.5) * a + 0.5 + random.uniform(-0.08, 0.08), 0, 1)
            ims.append(torch.from_numpy(np.ascontiguousarray(im))[None])
        return ims

    def __getitem__(self, i):
        r = self.cases.iloc[i]
        g = self.by.get(r.case_id, pd.DataFrame(columns=["modality", "path"]))
        out = {"y": torch.tensor(r.y), "id": r.case_id}
        for mod, kmax in (("mg", args.max_mg), ("us", args.max_us)):
            ims = self._load(g[g.modality == mod].path, kmax, mod) if mod in self.mods else []
            out[mod] = ims
        return out

def collate(batch):
    out = {"y": torch.stack([b["y"] for b in batch]), "id": [b["id"] for b in batch]}
    for mod in ("mg", "us"):
        ims = [im for b in batch for im in b[mod]]
        out[mod] = torch.stack(ims) if ims else None
        out[mod + "_owner"] = torch.tensor([j for j, b in enumerate(batch) for _ in b[mod]], dtype=torch.long)
    return out

# ---------------------------------------------------------------- model
class AttnMIL(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, feats, owner, B):
        out = feats.new_zeros(B, feats.shape[1])
        present = torch.zeros(B, dtype=torch.bool, device=feats.device)
        s = self.a(feats).squeeze(1)
        for j in owner.unique():
            m = owner == j
            w = torch.softmax(s[m], 0)[:, None]
            out[j] = (w * feats[m]).sum(0)
            present[j] = True
        return out, present

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.mods = args.modalities.split(",")
        self.enc, self.mil, self.proj = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        for mod, name in (("mg", args.mg_backbone), ("us", args.us_backbone)):
            if mod in self.mods:
                self.enc[mod] = timm.create_model(name, pretrained=bool(args.pretrained), num_classes=0, in_chans=1)
                if args.grad_ckpt:
                    self.enc[mod].set_grad_checkpointing(True)
                d = self.enc[mod].num_features
                self.mil[mod] = AttnMIL(d)
                self.proj[mod] = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3))
        din = 512 * len(self.mods) if args.fusion == "concat" else 512
        self.head = nn.Linear(din, 3)

    @torch.no_grad()
    def embed(self, b, B):
        out = {}
        for mod in self.mods:
            d = self.enc[mod].num_features
            if b[mod] is None:
                out[mod] = torch.zeros(B, d); continue
            f = self.enc[mod](b[mod].to(DEV))
            z, pres = self.mil[mod](f, b[mod + "_owner"].to(DEV), B)
            out[mod] = z.float().cpu()
        return out

    def forward(self, b, B):
        zs, ms = [], []
        for mod in self.mods:
            if b[mod] is None:
                zs.append(torch.zeros(B, 512, device=DEV)); ms.append(torch.zeros(B, device=DEV)); continue
            f = self.enc[mod](b[mod].to(DEV))
            z, pres = self.mil[mod](f, b[mod + "_owner"].to(DEV), B)
            zs.append(self.proj[mod](z) * pres[:, None]); ms.append(pres.float())
        Z, M = torch.stack(zs, 1), torch.stack(ms, 1)          # B x K x 512, B x K
        if args.fusion == "mean":   # missing modality drops out of numerator and denominator
            fused = (Z * M[..., None]).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
        else:
            fused = Z.flatten(1)
        return self.head(fused)


# ---------------------------------------------------------------- MDL-IIA-style joint model (Zhang et al. 2023, adapted)
class CBAM(nn.Module):
    """Intra-modality attention: channel + spatial attention on the CNN feature map (Woo et al. 2018)."""
    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c))
        self.sp = nn.Conv2d(2, 1, 7, padding=3)
    def forward(self, x):
        ca = torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3))))[:, :, None, None]
        x = x * ca
        sa = torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa

class XAttn(nn.Module):
    """Inter-modality attention: tokens of one modality attend to the tokens of the other."""
    def __init__(self, d=256, h=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, dropout=0.1, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
    def forward(self, q, kv, kv_pad, has_kv):
        kp = kv_pad.clone(); kp[~has_kv, 0] = False                      # avoid all-masked rows (NaN); output zeroed below
        a, _ = self.att(q, kv, kv, key_padding_mask=kp, need_weights=False)
        x = self.n1(q + a * has_kv[:, None, None].float())
        return self.n2(x + self.ff(x))

class IIANet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mods = ["mg", "us"]
        self.enc, self.cbam, self.proj, self.pool, self.x = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        for mod, name in (("mg", args.mg_backbone), ("us", args.us_backbone)):
            self.enc[mod] = timm.create_model(name, pretrained=bool(args.pretrained), num_classes=0, in_chans=1)
            if args.grad_ckpt:
                self.enc[mod].set_grad_checkpointing(True)
            c = self.enc[mod].num_features
            self.cbam[mod] = CBAM(c)
            self.proj[mod] = nn.Sequential(nn.Linear(c, 256), nn.GELU(), nn.Dropout(0.3))
            self.pool[mod] = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
            self.x[mod] = XAttn()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 3))

    def tokens(self, b, mod, B):
        """Image tokens per case: B x T x 256, padding mask (True = pad), presence."""
        T = args.max_mg if mod == "mg" else args.max_us
        tok = torch.zeros(B, T, 256, device=DEV); pad = torch.ones(B, T, dtype=torch.bool, device=DEV)
        if b[mod] is None:
            return tok, pad, torch.zeros(B, dtype=torch.bool, device=DEV)
        f = self.enc[mod].forward_features(b[mod].to(DEV))               # N x C x h x w
        v = self.proj[mod](self.cbam[mod](f).mean((2, 3)))
        own = b[mod + "_owner"].to(DEV); slot = torch.zeros_like(own)
        for j in own.unique():
            m = own == j; slot[m] = torch.arange(int(m.sum()), device=DEV)
        tok[own, slot] = v.to(tok.dtype); pad[own, slot] = False
        return tok, pad, ~pad.all(1)

    def forward(self, b, B):
        T = {m: self.tokens(b, m, B) for m in self.mods}
        zs, ps = [], []
        for m, o in (("mg", "us"), ("us", "mg")):
            tok, pad, pres = T[m]; otok, opad, opres = T[o]
            y = self.x[m](tok, otok, opad, opres)
            s = self.pool[m](y).squeeze(-1).masked_fill(pad, -1e4)
            w = torch.softmax(s.float(), 1).to(y.dtype)
            zs.append((w[..., None] * y).sum(1) * pres[:, None]); ps.append(pres.float())
        Z, P = torch.stack(zs, 1), torch.stack(ps, 1)
        fused = Z.sum(1) / P.sum(1, keepdim=True).clamp(min=1)
        return self.head(fused)

def focal_cb_loss(logits, y, counts, beta=0.9999, gamma=2.0):
    eff = (1 - beta ** counts) / (1 - beta)
    w = (1 / eff); w = w / w.sum() * len(counts)
    logp = F.log_softmax(logits, 1)
    pt = logp.gather(1, y[:, None]).exp().squeeze(1)
    return (-(w[y]) * (1 - pt) ** gamma * logp.gather(1, y[:, None]).squeeze(1)).mean()

# ---------------------------------------------------------------- train / eval
def metrics(y, prob):
    pred = prob.argmax(1)
    return dict(macro_auroc=roc_auc_score(y, prob, multi_class="ovr", average="macro"),
                bal_acc=balanced_accuracy_score(y, pred),
                pos_recall=recall_score(y, pred, labels=[2], average=None)[0])

@torch.no_grad()
def predict(model, dl):
    model.eval(); P, Y, I = [], [], []
    for b in dl:
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            P.append(torch.softmax(model(b, len(b["y"])).float(), 1).cpu())
        Y.append(b["y"]); I += b["id"]
    return torch.cat(Y).numpy(), torch.cat(P).numpy(), I

def load_cases():
    cases = pd.read_csv(os.path.join(args.work, "cases.csv"), dtype={"case_id": str, "birads": str})
    cases["y"] = cases.birads.map(map_label)
    cases["group"] = cases.case_id.map(patient_group)          # always recomputed (323 patients)
    return cases[cases.y >= 0].reset_index(drop=True)

def splits(cases, seed):
    """Deterministic patient-grouped outer folds + inner validation. Identical across train/fuse runs."""
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(sgkf.split(cases, cases.y, cases.group)):
        trc, tec = cases.iloc[tr], cases.iloc[te]
        assert not set(trc.group) & set(tec.group), "patient leakage!"
        inner = StratifiedGroupKFold(n_splits=max(2, min(5, int(np.bincount(trc.y).min()))), shuffle=True, random_state=seed)
        itr, iva = next(inner.split(trc, trc.y, trc.group))
        yield fold, trc.iloc[itr], trc.iloc[iva], tec

def stage_train():
    cases = load_cases()
    idx = pd.read_csv(os.path.join(args.work, "image_index.csv"), dtype={"case_id": str})
    tag = f"{args.modalities.replace(',', '+')}_{args.fusion}_{args.label_scheme}"
    print(tag, "| class counts:", cases.y.value_counts().sort_index().to_dict())
    oof_all, summary = [], []
    for seed in args.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        for fold, tri, vai, tec in splits(cases, seed):
            counts = torch.tensor(np.bincount(tri.y, minlength=3), dtype=torch.float, device=DEV)
            sw = (1.0 / np.bincount(tri.y, minlength=3))[tri.y.values]
            sampler = torch.utils.data.WeightedRandomSampler(sw, len(tri), replacement=True)
            mk = lambda df, tr_, smp=None: torch.utils.data.DataLoader(
                CaseDS(df, idx, tr_), batch_size=args.bs, sampler=smp, shuffle=False,
                num_workers=args.workers, collate_fn=collate)
            dl_tr, dl_va, dl_te = mk(tri, True, sampler), mk(vai, False), mk(tec, False)
            model = (IIANet() if args.fusion == "iia" else Net()).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
            best, best_state, patience = -1, None, 0
            for ep in range(args.epochs):
                model.train(); opt.zero_grad()
                for it_, b in enumerate(dl_tr):
                    with torch.autocast("cuda", enabled=DEV == "cuda"):
                        loss = focal_cb_loss(model(b, len(b["y"])).float(), b["y"].to(DEV), counts) / args.accum
                    scaler.scale(loss).backward()
                    if (it_ + 1) % args.accum == 0 or it_ + 1 == len(dl_tr):
                        scaler.step(opt); scaler.update(); opt.zero_grad()
                if DEV == "cuda" and ep == 0 and fold == 0:
                    print(f"peak GPU mem: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                sch.step()
                yv, pv, _ = predict(model, dl_va)
                try:
                    auc = roc_auc_score(yv, pv, multi_class="ovr", average="macro")
                except ValueError:
                    auc = 0.0
                if auc > best:
                    best, patience = auc, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience += 1
                if patience >= 7:
                    break
            model.load_state_dict(best_state)
            if args.save_emb and len(model.mods) == 1:
                mod = model.mods[0]; model.eval(); E, ids = [], []
                dl_all = mk(cases, False)
                for b in dl_all:
                    with torch.autocast("cuda", enabled=DEV == "cuda"):
                        E.append(model.embed(b, len(b["y"]))[mod])
                    ids += b["id"]
                np.savez(os.path.join(args.work, f"emb_{mod}_s{seed}_f{fold}.npz"),
                         ids=np.array(ids), emb=torch.cat(E).numpy())
            yt, pt, it = predict(model, dl_te)
            m = metrics(yt, pt); m.update(seed=seed, fold=fold, inner_val_auc=best)
            summary.append(m); print(m, flush=True)
            oof_all.append(pd.DataFrame(dict(case_id=it, y=yt, p0=pt[:, 0], p1=pt[:, 1], p2=pt[:, 2], seed=seed, fold=fold)))
    save_results(tag, oof_all, summary)

def save_results(tag, oof_all, summary):
    oof = pd.concat(oof_all); oof.to_csv(os.path.join(args.work, f"oof_{tag}.csv"), index=False)
    # pooled OOF: average each case's probs over seeds, then compute one metric over all cases
    ens = oof.groupby("case_id").agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    em = metrics(ens.y.values, ens[["p0", "p1", "p2"]].values)
    s = pd.DataFrame(summary)
    res = dict(tag=tag, per_fold_mean=s.mean(numeric_only=True).to_dict(),
               per_fold_std=s.std(numeric_only=True).to_dict(), pooled_oof=em)
    json.dump(res, open(os.path.join(args.work, f"results_{tag}.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))

# ---------------------------------------------------------------- late fusion on saved embeddings
class FuseHead(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.5)) for d in dims])
        self.head = nn.Linear(256 * len(dims) if args.fusion == "concat" else 256, 3)

    def forward(self, xs, M):  # xs: list of B x d, M: B x K presence mask
        Z = torch.stack([p(x) for p, x in zip(self.proj, xs)], 1) * M[..., None]
        if args.fusion == "mean":
            f = Z.sum(1) / M.sum(1, keepdim=True).clamp(min=1)
        else:
            f = Z.flatten(1)
        return self.head(f)

def stage_fuse():
    cases = load_cases(); mods = args.modalities.split(",")
    tag = f"late{'' if args.emb_source == 'cnn' else '_fm'}_{'+'.join(mods)}_{args.fusion}_{args.label_scheme}"
    drops = ["none", "mg", "us"] if args.eval_drop == "all" else [args.eval_drop]
    extra = {d: [] for d in drops if d != "none"}
    if args.eval_drop not in ("none", "all"):
        tag += f"_md{args.mod_dropout}_drop{args.eval_drop}"
    fm = {}
    if args.emb_source == "fm":
        for mod in mods:
            fn = os.path.join(args.work, f"emb_fm_{mod}.npz")
            if not os.path.exists(fn):
                raise SystemExit(f"{fn} yo'q: avval python bcmid_fm.py --modalities {mod} ni ishga tushiring")
            z = np.load(fn); fm[mod] = dict(zip(z["ids"], z["emb"]))
    oof_all, summary = [], []
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for fold, tri, vai, tec in splits(cases, seed):
            E = dict(fm)
            for mod in (mods if args.emb_source == "cnn" else []):
                fn = os.path.join(args.work, f"emb_{mod}_s{seed}_f{fold}.npz")
                if not os.path.exists(fn):
                    raise SystemExit(f"{fn} yo'q: avval --stage train --modalities {mod} --seeds {seed} ni ishga tushiring")
                z = np.load(fn); E[mod] = dict(zip(z["ids"], z["emb"]))
            X = lambda df: [torch.tensor(np.stack([E[m][c] for c in df.case_id]), dtype=torch.float) for m in mods]
            Y = lambda df: torch.tensor(df.y.values)
            Xtr, Xva, Xte = X(tri), X(vai), X(tec)
            ytr, yva, yte = Y(tri), Y(vai), Y(tec)
            counts = torch.tensor(np.bincount(tri.y, minlength=3), dtype=torch.float)
            net = FuseHead([x.shape[1] for x in Xtr])
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
            best, best_state, pat = -1, None, 0
            for ep in range(300):
                net.train()
                perm = torch.randperm(len(ytr))
                for i in range(0, len(perm), 32):
                    j = perm[i:i + 32]
                    M = torch.ones(len(j), len(mods))
                    if len(mods) > 1 and args.mod_dropout > 0:  # drop one modality at random (never both)
                        drop = torch.rand(len(j)) < args.mod_dropout
                        M[drop, torch.randint(len(mods), (int(drop.sum()),))] = 0
                    loss = focal_cb_loss(net([x[j] for x in Xtr], M), ytr[j], counts)
                    opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    pv = torch.softmax(net(Xva, torch.ones(len(yva), len(mods))), 1).numpy()
                try:
                    auc = roc_auc_score(yva.numpy(), pv, multi_class="ovr", average="macro")
                except ValueError:
                    auc = 0.0
                if auc > best:
                    best, pat = auc, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    pat += 1
                if pat >= 30:
                    break
            net.load_state_dict(best_state); net.eval()
            with torch.no_grad():
                def pred_with(drop):
                    Mte = torch.ones(len(yte), len(mods))
                    if drop in mods:
                        Mte[:, mods.index(drop)] = 0
                    return torch.softmax(net(Xte, Mte), 1).numpy()
                pt = pred_with(args.eval_drop if args.eval_drop != "all" else "none")
                for d in extra:
                    q = pred_with(d)
                    extra[d].append(pd.DataFrame(dict(case_id=tec.case_id.values, y=yte.numpy(), p0=q[:, 0], p1=q[:, 1], p2=q[:, 2], seed=seed, fold=fold)))
            m = metrics(yte.numpy(), pt); m.update(seed=seed, fold=fold, inner_val_auc=best)
            summary.append(m); print(m, flush=True)
            oof_all.append(pd.DataFrame(dict(case_id=tec.case_id.values, y=yte.numpy(), p0=pt[:, 0], p1=pt[:, 1], p2=pt[:, 2], seed=seed, fold=fold)))
    save_results(tag, oof_all, summary)
    for d, lst in (extra.items() if args.eval_drop == "all" else []):
        o = pd.concat(lst); fn = os.path.join(args.work, f"oof_{tag}_md{args.mod_dropout}_drop{d}.csv"); o.to_csv(fn, index=False)
        e = o.groupby("case_id").agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
        print(f"[drop {d}] pooled", json.dumps({k: float(v) for k, v in metrics(e.y.values, e[["p0", "p1", "p2"]].values).items()}))

if __name__ == "__main__":
    {"cache": stage_cache, "train": stage_train, "fuse": stage_fuse}[args.stage]()
