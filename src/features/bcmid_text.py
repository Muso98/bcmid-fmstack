"""
Text side of the two frozen vision-language FMs, for BI-RADS-lexicon concept scores.
Outputs (in --work):
  mc_proj.npz      : all Mammo-CLIP checkpoint tensors that are not image/text encoder weights (projections, logit_scale)
  mc_text.npz      : Mammo-CLIP text features per prompt (raw CLS + mean pooled, and projected if projection found)
  sig_text.npz     : MedSigLIP text features per prompt (joint space)
  prompts.json     : the prompt list (concept, polarity, template)
"""
import os, json, re, argparse, numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument("--work", default="/kaggle/working"); a = p.parse_known_args()[0]
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- BI-RADS lexicon concepts: (name, positive phrase, negative phrase)
MG = [("mass", "mass", "no mass"),
      ("malignancy", "malignancy", "no malignancy"),
      ("susp_calc", "suspicious calcification", "no suspicious calcification"),
      ("calc", "calcification", "no calcification"),
      ("distortion", "architectural distortion", "no architectural distortion"),
      ("asymmetry", "focal asymmetry", "no asymmetry"),
      ("spiculated", "spiculated mass", "circumscribed mass"),
      ("irregular", "irregular mass", "oval mass"),
      ("pleomorphic", "fine pleomorphic calcifications", "benign coarse calcifications"),
      ("linear_calc", "fine linear branching calcifications", "scattered benign calcifications"),
      ("density", "extremely dense breast tissue", "fatty breast tissue"),
      ("skin", "skin thickening", "normal skin"),
      ("lymph", "enlarged axillary lymph node", "normal axillary lymph node"),
      ("nipple", "nipple retraction", "normal nipple"),
      ("biopsy", "highly suggestive of malignancy, biopsy recommended", "negative, routine screening recommended")]
US = [("malignant", "a malignant breast lesion", "a benign breast lesion"),
      ("irregular", "an irregular hypoechoic mass", "an oval circumscribed mass"),
      ("margin", "a mass with spiculated margins", "a mass with circumscribed margins"),
      ("shadow", "posterior acoustic shadowing", "posterior acoustic enhancement"),
      ("orient", "a mass taller than wide, not parallel to the skin", "a mass wider than tall, parallel to the skin"),
      ("solid", "a solid mass", "a simple anechoic cyst"),
      ("complex", "a complex cystic and solid mass", "a simple cyst"),
      ("microcalc", "microcalcifications within the mass", "no calcifications"),
      ("lesion", "a breast lesion", "normal breast tissue without a lesion"),
      ("lymph", "an abnormal lymph node with cortical thickening", "a normal lymph node with fatty hilum"),
      ("echo", "a heterogeneous echo pattern", "a homogeneous echo pattern"),
      ("distortion", "architectural distortion", "normal breast architecture"),
      ("vascular", "internal vascularity", "no internal vascularity"),
      ("biopsy", "suspicious for malignancy, biopsy recommended", "benign finding, routine follow-up")]
T_MG = ["{}", "mammogram showing {}", "{} in the breast"]
T_US = ["{}", "breast ultrasound showing {}", "an ultrasound image of {}"]

def prompts(C, T):
    L = []
    for name, pos, neg in C:
        for pol, ph in ((1, pos), (0, neg)):
            for t in T: L.append(dict(concept=name, pol=pol, text=t.format(ph)))
    return L
P_MG, P_US = prompts(MG, T_MG), prompts(US, T_US)
json.dump({"mg": P_MG, "us": P_US}, open(f"{a.work}/prompts.json", "w"), indent=1)

# ---------------- Mammo-CLIP text encoder (BioClinicalBERT) + projections
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer
path = hf_hub_download("shawn24/Mammo-CLIP", "Pre-trained-checkpoints/b5-model-best-epoch-7.tar")
ck = torch.load(path, map_location="cpu", weights_only=False)
print("top-level keys:", list(ck.keys())[:20] if isinstance(ck, dict) else type(ck))
if isinstance(ck, dict) and "config" in ck: print("config:", str(ck["config"])[:3000])
sd = ck.get("model", ck.get("state_dict", ck))
groups = {}
for k, v in sd.items():
    g = k.split(".")[0]; groups.setdefault(g, []).append((k, tuple(v.shape) if hasattr(v, "shape") else None))
for g, L in groups.items(): print(f"[{g}] {len(L)} tensors; e.g. {L[:3]}")
other = {k: v.float().numpy() for k, v in sd.items() if torch.is_tensor(v) and not k.startswith("image_encoder") and "text_encoder" not in k}
print("non-encoder tensors:", {k: v.shape for k, v in other.items()})
np.savez(f"{a.work}/mc_proj.npz", **{k.replace(".", "__"): v for k, v in other.items()})

tname = "emilyalsentzer/Bio_ClinicalBERT"
try:
    cfg = ck.get("config", {}); s = json.dumps(cfg, default=str)
    m = re.search(r'"(?:pretrained|name|model_name)[^"]*"\s*:\s*"([^"]*[Bb][Ee][Rr][Tt][^"]*)"', s)
    if m: tname = m.group(1)
except Exception: pass
print("text model:", tname)
tok = AutoTokenizer.from_pretrained(tname); bert = AutoModel.from_pretrained(tname)
tsd = {k: v for k, v in sd.items() if "text_encoder" in k}
best = None
for strip in sorted({k[:k.index(sub)] for k in tsd for sub in ("embeddings.", "encoder.", "pooler.") if sub in k}, key=len):
    cand = {k[len(strip):]: v for k, v in tsd.items() if k.startswith(strip)}
    r = bert.load_state_dict(cand, strict=False)
    n_ok = len(bert.state_dict()) - len(r.missing_keys)
    print(f"prefix '{strip}': loaded {n_ok}/{len(bert.state_dict())}, unexpected {len(r.unexpected_keys)}")
    if best is None or n_ok > best[1]: best = (strip, n_ok)
cand = {k[len(best[0]):]: v for k, v in tsd.items() if k.startswith(best[0])}
bert.load_state_dict(cand, strict=False); bert.eval().to(DEV)
texts = [x["text"] for x in P_MG]
with torch.no_grad():
    b = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEV)
    h = bert(**b).last_hidden_state
    cls = h[:, 0].cpu().numpy(); msk = b["attention_mask"][..., None].float()
    mean = ((h * msk).sum(1) / msk.sum(1)).cpu().numpy()
    eos_idx = b["attention_mask"].sum(1) - 1                      # Mammo-CLIP config: pooling = "eos" ([SEP] token)
    eos = h[torch.arange(h.shape[0], device=h.device), eos_idx].cpu().numpy()
np.savez(f"{a.work}/mc_text.npz", cls=cls, mean=mean, eos=eos, loaded=best[1], total=len(bert.state_dict()))
print("Mammo-CLIP text:", cls.shape, "weights loaded", best)

# ---------------- MedSigLIP text
name = "google/medsiglip-448"
m = AutoModel.from_pretrained(name, token=os.environ.get("HF_TOKEN")).eval().to(DEV)
st = AutoTokenizer.from_pretrained(name, token=os.environ.get("HF_TOKEN"))
with torch.no_grad():
    b = st([x["text"] for x in P_US], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(DEV)
    o = m.get_text_features(**b)
    if not torch.is_tensor(o): o = o.pooler_output if getattr(o, "pooler_output", None) is not None else o[0]
np.savez(f"{a.work}/sig_text.npz", emb=o.float().cpu().numpy(),
         logit_scale=float(m.logit_scale.exp()) if hasattr(m, "logit_scale") else 0.0,
         logit_bias=float(m.logit_bias) if hasattr(m, "logit_bias") else 0.0)
print("MedSigLIP text:", tuple(o.shape))
