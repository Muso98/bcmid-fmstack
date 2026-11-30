"""Grad-CAM for the FM-Stack base learners (frozen Mammo-CLIP / MedSigLIP + fold-specific logistic regression).
For each selected case, the logistic regression of the outer fold in which the case was a TEST case (seed 0) is used,
so the maps explain out-of-fold predictions. Target = logit of the case's true (= predicted) class minus the mean logit.
Outputs: /kaggle/working/gradcam/<case>_<image>.png overlays + cams.npz."""
import os, sys, glob, re, base64, io, numpy as np, torch, torch.nn.functional as F, cv2
sys.argv += ["--bs", "1"]
import bcmid_fm as fm
DEV = fm.DEV; OUT = "/kaggle/working/gradcam"; os.makedirs(OUT, exist_ok=True)
W = dict(np.load("lr_weights.npz"))
CASES = {"1019y18": 2, "1893y11": 2, "2829y16": 2, "05439y20": 1, "0568y19": 0}
root = fm.find_root()

def lr_logit(x, c, m, k):
    mu, sc = torch.tensor(W[f"{c}|{m}|mean"], device=DEV, dtype=torch.float32), torch.tensor(W[f"{c}|{m}|scale"], device=DEV, dtype=torch.float32)
    coef, b = torch.tensor(W[f"{c}|{m}|coef"], device=DEV, dtype=torch.float32), torch.tensor(W[f"{c}|{m}|b"], device=DEV, dtype=torch.float32)
    z = ((x - mu) / sc) @ coef.T + b
    return z[k] - z.mean(), torch.softmax(z, 0)

def overlay(gray, cam, path, title):
    cam = cv2.resize(cam, (gray.shape[1], gray.shape[0])); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    g8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8); heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)
    cv2.imwrite(path, out); cv2.imwrite(path.replace(".png", "_raw.png"), g8)
    return cam

# ---------------- MG: Mammo-CLIP
enc = fm.load_mammoclip().to(DEV).eval().float()
feat_fn = enc.model.extract_features if hasattr(enc.model, "extract_features") else enc.model.forward_features
cams = {}
for c, k in CASES.items():
    files = sorted(glob.glob(os.path.join(root, c, "Mammogram", "*.png"))); items = []
    for f in files:
        side = re.search(r"_([LR])_", os.path.basename(f) + "_"); a = fm.prep_mg(f, side.group(1) if side else "?")
        if a is not None: items.append((f, a))
    with torch.no_grad():
        E0 = torch.stack([feat_fn(torch.tensor(a[None], device=DEV).repeat(1, 3, 1, 1)).mean((2, 3))[0] for _, a in items])
    for i, (f, a) in enumerate(items):                      # one image with gradient at a time, the others held constant
        with torch.no_grad(): fmap = feat_fn(torch.tensor(a[None], device=DEV).repeat(1, 3, 1, 1))
        fmap = fmap.detach().requires_grad_(True)            # Grad-CAM needs d(target)/d(last feature map) only
        E = torch.cat([E0[:i], fmap.mean((2, 3)), E0[i + 1:]]); x = torch.cat([E.mean(0), E.max(0).values])
        target, prob = lr_logit(x, c, "mc", k); target.backward()
        w = fmap.grad.mean((2, 3), keepdim=True); cam = F.relu((w * fmap).sum(1))[0].detach().cpu().numpy()
        name = os.path.basename(f)[:-4]; cams[f"{c}|{name}"] = overlay(a[0] * fm.MG_STD + fm.MG_MEAN, cam, f"{OUT}/{c}_{name}.png", name)
        del fmap; torch.cuda.empty_cache() if DEV == "cuda" else None
    print(c, "MG p =", prob.detach().cpu().numpy().round(3), flush=True)
del enc; torch.cuda.empty_cache() if DEV == "cuda" else None

# ---------------- US: MedSigLIP (Grad-CAM on the last-layer patch tokens)
fm.args.us_fm = "medsiglip"
from transformers import AutoModel
hf = AutoModel.from_pretrained("google/medsiglip-448", token=os.environ.get("HF_TOKEN"), dtype=torch.float32).to(DEV).eval()
vm = hf.vision_model
for c, k in CASES.items():
    files = sorted(glob.glob(os.path.join(root, c, "Ultrasound", "*.png"))); items = [(f, fm.prep_us(f, 448)) for f in files]
    items = [(f, a) for f, a in items if a is not None]
    with torch.no_grad():
        E0 = torch.stack([vm(pixel_values=torch.tensor(a[None], device=DEV)).pooler_output[0] for _, a in items])
    for i, (f, a) in enumerate(items):
        with torch.no_grad(): tok = vm(pixel_values=torch.tensor(a[None], device=DEV)).last_hidden_state
        tok = tok.detach().requires_grad_(True); pooled = vm.head(tok)          # SigLIP: pooler_output = head(last_hidden_state)
        E = torch.cat([E0[:i], pooled, E0[i + 1:]]); x = torch.cat([E.mean(0), E.max(0).values])
        target, prob = lr_logit(x, c, "sig", k); target.backward()
        w = tok.grad[0].mean(0); cam = F.relu(tok[0] @ w).detach().cpu().numpy(); n = int(round(cam.shape[0] ** 0.5))
        cam = cam[-n * n:].reshape(n, n); name = os.path.basename(f)[:-4]
        cams[f"{c}|{name}"] = overlay(a[0] * 0.5 + 0.5, cam, f"{OUT}/{c}_{name}.png", name)
    print(c, "US p =", prob.detach().cpu().numpy().round(3), flush=True)
np.savez_compressed(f"{OUT}/cams.npz", **cams)
print("done", len(cams), "maps")
