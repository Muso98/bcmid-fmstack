"""
BCMID — LoRA adaptation of the same foundation encoders used by FM-Stack (Mammo-CLIP B5 for MG, MedSigLIP-448 for US),
trained on the SAME patient-grouped folds (splits/folds_seed_fold_role.csv: train / inner_val / test, 5 folds x 3 seeds).

Answers the question "what if the encoders are adapted instead of frozen?" on identical folds.
LoRA (rank r) is added to the top of each encoder; the frozen lower part is computed once and cached:
  MG: Mammo-CLIP EfficientNet-B5, LoRA on all 1x1 convolutions (expand/project) of stages 6-7 (blocks 27-38) and conv_head
  US: MedSigLIP-448, LoRA on q/k/v/out projections of the last K transformer layers (default 4); post-LN + MAP head trainable
Case representation and head mirror FM-Stack: per-image features -> [mean || max] per modality -> LayerNorm -> linear.
Runs per seed/fold: 'mg', 'us' (single modality) and 'fusion' (both branches + linear head on the concatenation).
Class-balanced cross-entropy, AdamW, early stopping on inner_val macro AUROC; the encoder below the LoRA blocks never changes.

Stages:
  python bcmid_lora.py --stage cache                 # frozen lower-part activations (fp16) -> /kaggle/working/cache_*.pt
  python bcmid_lora.py --stage train --runs fusion,mg,us --seeds 0 1 2
  python bcmid_lora.py --stage summary
Resumable: every finished (run, seed, fold) is written to lora_preds.csv and skipped on restart.
"""
import argparse, glob, json, os, re, sys, time, copy, math, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--stage", choices=["cache", "train", "summary"], required=True)
p.add_argument("--depth", choices=["top", "full"], default="top")   # full: LoRA in every block/layer, gradient checkpointing
p.add_argument("--max_us_train", type=int, default=8)  # full depth: US images sampled per case per step
p.add_argument("--data_root", default="/kaggle/input")
p.add_argument("--work", default="/kaggle/working")
p.add_argument("--splits", default="")          # folder with folds_seed_fold_role.csv + cases_patients_labels.csv
p.add_argument("--runs", default="fusion,mg,us")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--rank", type=int, default=8)
p.add_argument("--alpha", type=float, default=16)
p.add_argument("--us_layers", type=int, default=4)
p.add_argument("--mg_block", type=int, default=27)  # first adapted B5 block (stage 6)
p.add_argument("--lr", type=float, default=1e-4)    # LoRA
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--bs", type=int, default=4)         # cases per optimiser step
p.add_argument("--max_us", type=int, default=16)
p.add_argument("--time_budget_h", type=float, default=11.3)
p.add_argument("--dummy", type=int, default=0)      # tiny random encoders + synthetic data (offline test)
args = p.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
W = args.work; os.makedirs(W, exist_ok=True)
sys.argv = [sys.argv[0]]                            # bcmid_fm parses its own args at import
sys.path.insert(0, W)
import bcmid_fm as fm                               # preprocessing + encoder loaders identical to the frozen pipeline
fm.args.data_root = args.data_root
if args.dummy:
    fm.args.dummy = 1; args.mg_block = 10

# ------------------------------------------------------------------ LoRA modules
class LoRAConv1x1(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Conv2d(base.in_channels, r, 1, bias=False)
        self.B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight)
        self.s = alpha / r
    def forward(self, x):
        return self.base(x) + self.s * self.B(self.A(x.to(self.A.weight.dtype))).to(x.dtype)

class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False); self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight)
        self.s = alpha / r
    def forward(self, x):
        return self.base(x) + self.s * self.B(self.A(x.to(self.A.weight.dtype))).to(x.dtype)

def wrap_conv1x1(mod, r, a):
    n = 0
    for name, ch in list(mod.named_children()):
        if isinstance(ch, nn.Conv2d) and ch.kernel_size == (1, 1) and ch.groups == 1 and ch.in_channels > 16 and "_se_" not in name:
            setattr(mod, name, LoRAConv1x1(ch, r, a)); n += 1
        else:
            n += wrap_conv1x1(ch, r, a)
    return n

# ------------------------------------------------------------------ encoders split into frozen bottom / adaptable top
def tiny_effnet():
    from efficientnet_pytorch import EfficientNet
    return EfficientNet.from_name("efficientnet-b0")

class MGTop(nn.Module):
    """Blocks >= mg_block of the lukemelas EfficientNet + conv_head/bn1 + avg pool."""
    def __init__(self, net, start):
        super().__init__()
        self.blocks = nn.ModuleList(net._blocks[start:]); self.conv_head, self.bn1, self.swish = net._conv_head, net._bn1, net._swish
    def forward(self, x):
        for b in self.blocks:
            x = b(x, drop_connect_rate=None)
        x = self.swish(self.bn1(self.conv_head(x)))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

def mg_bottom(net, x, start):
    x = net._swish(net._bn0(net._conv_stem(x)))
    for b in net._blocks[:start]:
        x = b(x, drop_connect_rate=None)
    return x

class MGFull(nn.Module):
    """Whole EfficientNet-B5: frozen stem, all blocks (LoRA, checkpointed), conv_head, avg pool. Input: 1-channel crop."""
    def __init__(self, net):
        super().__init__()
        self.stem, self.bn0 = net._conv_stem, net._bn0
        self.blocks = nn.ModuleList(net._blocks); self.conv_head, self.bn1, self.swish = net._conv_head, net._bn1, net._swish
    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        with torch.no_grad():
            x = self.swish(self.bn0(self.stem(x)))
        for b in self.blocks:
            x = torch.utils.checkpoint.checkpoint(lambda t, b=b: b(t, drop_connect_rate=None), x, use_reentrant=False) if torch.is_grad_enabled() else b(x, drop_connect_rate=None)
        x = self.swish(self.bn1(self.conv_head(x)))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

class USFull(nn.Module):
    """Whole MedSigLIP vision tower: frozen patch/position embeddings, all layers (LoRA, checkpointed), post-LN, MAP head."""
    def __init__(self, vt):
        super().__init__()
        self.emb = vt.embeddings; self.layers = nn.ModuleList(vt.encoder.layers); self.post, self.head = vt.post_layernorm, vt.head
    def forward(self, x):
        with torch.no_grad():
            h = self.emb(x)
        def run(t, l):
            o = l(t, None); return o[0] if isinstance(o, (tuple, list)) else o
        for l in self.layers:
            h = torch.utils.checkpoint.checkpoint(run, h, l, use_reentrant=False) if torch.is_grad_enabled() else run(h, l)
        return self.head(self.post(h))

def load_mg():
    if args.dummy:
        return tiny_effnet(), 3
    enc = fm.load_mammoclip()
    assert isinstance(enc, fm.MammoClipEncLM), "expected lukemelas Mammo-CLIP B5"
    return enc.model, 3

def vision_tower(hf):
    vt = hf.vision_model if hasattr(hf, "vision_model") else hf
    return vt.vision_model if hasattr(vt, "vision_model") else vt

class USTop(nn.Module):
    def __init__(self, vt, k):
        super().__init__()
        self.layers = nn.ModuleList(vt.encoder.layers[-k:]); self.post, self.head = vt.post_layernorm, vt.head
    def forward(self, h):
        for l in self.layers:
            o = l(h, None); h = o[0] if isinstance(o, (tuple, list)) else o
        return self.head(self.post(h))

def load_us():
    if args.dummy:
        from transformers import SiglipVisionConfig, SiglipVisionModel
        cfg = SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, image_size=448, patch_size=56)
        return SiglipVisionModel(cfg).eval(), 448
    e = fm.SigLipEnc()
    return e.hf, e.size

# ------------------------------------------------------------------ data
def splits_dir():
    if args.splits:
        return args.splits
    d = os.path.join(W, "splits"); os.makedirs(d, exist_ok=True)
    for f in ("folds_seed_fold_role.csv", "cases_patients_labels.csv"):
        if not os.path.exists(os.path.join(d, f)):
            import urllib.request
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/Muso98/bcmid-fmstack/main/splits/{f}", os.path.join(d, f))
    return d

def list_images():
    root = fm.find_root(); files = sorted(glob.glob(os.path.join(root, "*", "*", "*.png")))
    out = {"mg": [], "us": []}
    for f in files:
        parts = f.split(os.sep); mod = {"Mammogram": "mg", "Ultrasound": "us"}.get(parts[-2])
        if mod:
            m = re.search(r"_([LR])_", os.path.basename(f) + "_")
            out[mod].append((parts[-3], f, m.group(1) if m else "?"))
    return out

# ------------------------------------------------------------------ stage: cache
@torch.no_grad()
def stage_cache_inputs():
    items = list_images(); print({k: len(v) for k, v in items.items()})
    net, _ = load_mg(); net = net.to(DEV).eval(); full = MGFull(net).eval()
    feats, ids, chk = [], [], []
    for i, (cid, path, side) in enumerate(items["mg"]):
        a = fm.prep_mg(path, side)
        if a is None:
            print("SKIP", path); continue
        x = torch.from_numpy(a)[None].to(DEV)
        if i < 3:
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                ref = F.adaptive_avg_pool2d(net.extract_features(x.repeat(1, 3, 1, 1)), 1).flatten(1).float()
                chk.append(F.cosine_similarity(ref, full(x).float()).item())
        feats.append(x[0].half().cpu()); ids.append(cid)
        if i % 100 == 0: print(f"  mg {i}/{len(items['mg'])}  {time.time()-T0:.0f}s", flush=True)
    print("MG check cos(encoder, full-LoRA path):", np.round(chk, 5))
    torch.save({"ids": ids, "x": feats}, os.path.join(W, "inp_mg.pt")); del net, full, feats; torch.cuda.empty_cache()
    hf, S = load_us(); hf = hf.to(DEV).eval(); vt = vision_tower(hf); full = USFull(vt).eval()
    feats, ids, chk = [], [], []
    for i, (cid, path, side) in enumerate(items["us"]):
        a = fm.prep_us(path, S)
        if a is None:
            print("SKIP", path); continue
        x = torch.from_numpy(a)[None].to(DEV).to(next(vt.parameters()).dtype)
        if i < 3:
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                chk.append(F.cosine_similarity(vt(pixel_values=x).pooler_output.float(), full(x).float()).item())
        feats.append(x[0].half().cpu()); ids.append(cid)
    print("US check cos(encoder, full-LoRA path):", np.round(chk, 5))
    torch.save({"ids": ids, "x": feats}, os.path.join(W, "inp_us.pt"))
    print("input cache done", f"{time.time()-T0:.0f}s")

@torch.no_grad()
def stage_cache():
    if args.depth == "full":
        return stage_cache_inputs()
    items = list_images(); print({k: len(v) for k, v in items.items()})
    # MG
    net, _ = load_mg(); net = net.to(DEV).eval()
    top = MGTop(net, args.mg_block).eval()
    feats, ids, chk = [], [], []
    for i, (cid, path, side) in enumerate(items["mg"]):
        a = fm.prep_mg(path, side)
        if a is None:
            print("SKIP", path); continue
        x = torch.from_numpy(a)[None].to(DEV).repeat(1, 3, 1, 1)
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            h = mg_bottom(net, x, args.mg_block)
            if i < 3:   # cached path must reproduce the frozen Mammo-CLIP embedding
                full = F.adaptive_avg_pool2d(net.extract_features(x), 1).flatten(1).float()
                chk.append(F.cosine_similarity(full, top(h).float()).item())
        feats.append(h[0].half().cpu()); ids.append(cid)
        if i % 100 == 0: print(f"  mg {i}/{len(items['mg'])}  {time.time()-T0:.0f}s", flush=True)
    print("MG check cos(full, cached top):", np.round(chk, 5))
    torch.save({"ids": ids, "x": feats}, os.path.join(W, "cache_mg.pt")); del net, top, feats; torch.cuda.empty_cache()
    # US
    hf, S = load_us(); hf = hf.to(DEV).eval(); vt = vision_tower(hf)
    L = len(vt.encoder.layers); grab = {}
    hook = vt.encoder.layers[L - args.us_layers].register_forward_pre_hook(
        lambda m, a, kw: grab.__setitem__("h", (a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True)
    top = USTop(vt, args.us_layers).eval()
    feats, ids, chk = [], [], []
    for i, (cid, path, side) in enumerate(items["us"]):
        a = fm.prep_us(path, S)
        if a is None:
            print("SKIP", path); continue
        x = torch.from_numpy(a)[None].to(DEV).to(next(vt.parameters()).dtype)
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            pooled = vt(pixel_values=x).pooler_output
            if i < 3:
                chk.append(F.cosine_similarity(pooled.float(), top(grab["h"]).float()).item())
        feats.append(grab["h"][0].half().cpu()); ids.append(cid)
        if i % 100 == 0: print(f"  us {i}/{len(items['us'])}  {time.time()-T0:.0f}s", flush=True)
    hook.remove(); print("US check cos(full, cached top):", np.round(chk, 5))
    torch.save({"ids": ids, "x": feats}, os.path.join(W, "cache_us.pt"))
    print("cache done", f"{time.time()-T0:.0f}s")

# ------------------------------------------------------------------ model
class Branch(nn.Module):
    def __init__(self, top, dim):
        super().__init__(); self.top, self.ln = top, nn.LayerNorm(2 * dim)
    def forward(self, xs):                      # xs: n_images x ... -> [mean || max]
        f = self.top(xs).float()
        return self.ln(torch.cat([f.mean(0), f.amax(0)]))

class CaseModel(nn.Module):
    def __init__(self, branches, dims):
        super().__init__()
        self.br = nn.ModuleDict(branches); self.drop = nn.Dropout(0.3); self.head = nn.Linear(sum(2 * d for d in dims), 3)
    def forward(self, case):
        z = torch.cat([self.br[m](case[m]) for m in self.br])
        return self.head(self.drop(z))

def build_branch(mod, base):
    top = copy.deepcopy(base).float()
    for q in top.parameters(): q.requires_grad = False
    if mod == "mg":
        n = wrap_conv1x1(top, args.rank, args.alpha)
        dim = top.conv_head.out_channels if hasattr(top.conv_head, "out_channels") else top.conv_head.base.out_channels
    else:
        n = 0
        for l in top.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(l.self_attn, nm, LoRALinear(getattr(l.self_attn, nm), args.rank, args.alpha)); n += 1
        for q in list(top.post.parameters()) + list(top.head.parameters()): q.requires_grad = True
        dim = top.post.normalized_shape[0]
    top.eval()                                      # BN statistics frozen, no drop-connect
    return Branch(top, dim), dim, n

def macro_auc(y, P):
    return float(np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)]))

# ------------------------------------------------------------------ stage: train
def stage_train():
    sd = splits_dir()
    folds = pd.read_csv(os.path.join(sd, "folds_seed_fold_role.csv"), dtype={"case_id": str})
    lab = pd.read_csv(os.path.join(sd, "cases_patients_labels.csv"), dtype={"case_id": str}).set_index("case_id")
    C = {}
    for mod in ("mg", "us"):
        z = torch.load(os.path.join(W, f"{'inp' if args.depth == 'full' else 'cache'}_{mod}.pt"))
        d = {}
        for cid, x in zip(z["ids"], z["x"]): d.setdefault(cid, []).append(x)
        C[mod] = {k: torch.stack(v[: args.max_us] if mod == "us" else v) for k, v in d.items()}
    print("cached cases:", {m: len(v) for m, v in C.items()})
    # frozen tops (built once on CPU, deep-copied per run)
    if args.dummy:
        mg_net = tiny_effnet(); hf, _ = load_us()
    else:
        mg_net, _ = load_mg(); hf, _ = load_us()
    bases = {"mg": MGFull(mg_net), "us": USFull(vision_tower(hf))} if args.depth == "full" else {"mg": MGTop(mg_net, args.mg_block), "us": USTop(vision_tower(hf), args.us_layers)}
    del mg_net, hf
    out_csv = os.path.join(W, "lora_preds.csv" if args.depth == "top" else "lora_full_preds.csv")
    done = set()
    if os.path.exists(out_csv):
        d0 = pd.read_csv(out_csv, dtype={"case_id": str}); done = set(zip(d0.run, d0.seed, d0.fold))
    log = open(os.path.join(W, f"lora{'' if args.depth == 'top' else '_full'}_log.txt"), "a")
    for run in args.runs.split(","):
        mods = ["mg", "us"] if run == "fusion" else [run]
        for s in args.seeds:
            for f in range(5):
                if (run, s, f) in done:
                    continue
                if (time.time() - T0) / 3600 > args.time_budget_h:
                    print("time budget reached — rerun to resume"); return
                ff = folds[(folds.seed == s) & (folds.outer_fold == f)]
                tr, va, te = [ff[ff.role == r].case_id.tolist() for r in ("train", "inner_val", "test")]
                tr = [c for c in tr if all(c in C[m] for m in mods)]
                torch.manual_seed(1000 * s + f); random.seed(1000 * s + f); np.random.seed(1000 * s + f)
                brs, dims, nl = {}, [], 0
                for m in mods:
                    b, dm, n = build_branch(m, bases[m]); brs[m] = b; dims.append(dm); nl += n
                model = CaseModel(brs, dims).to(DEV)
                lora = [q for n_, q in model.named_parameters() if q.requires_grad and (".A." in n_ or ".B." in n_)]
                rest = [q for n_, q in model.named_parameters() if q.requires_grad and not (".A." in n_ or ".B." in n_)]
                opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": rest, "lr": args.lr_head}], weight_decay=args.wd)
                ytr = lab.loc[tr, "label_3class"].values
                w = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=DEV)
                trainable = {n_ for n_, q in model.named_parameters() if q.requires_grad}
                scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
                def predict(ids):
                    model.eval(); P = []
                    with torch.no_grad(), torch.autocast("cuda", enabled=DEV == "cuda"):
                        for c in ids:
                            P.append(F.softmax(model({m: C[m][c].to(DEV).float() for m in mods}).float(), -1).cpu().numpy())
                    return np.stack(P)
                def sample(x, m):
                    if args.depth == "full" and m == "us" and len(x) > args.max_us_train:
                        x = x[torch.randperm(len(x))[: args.max_us_train]]
                    return x.to(DEV).float()
                best, best_state, bad, ep_used = -1, None, 0, 0
                yva = lab.loc[va, "label_3class"].values
                for ep in range(args.epochs):
                    model.train(); [b.top.eval() for b in model.br.values()]
                    order = np.random.permutation(len(tr)); tl = 0
                    for i in range(0, len(order), args.bs):
                        opt.zero_grad(set_to_none=True)
                        idx = order[i:i + args.bs]; wsum = float(w[torch.tensor(ytr[idx], device=DEV)].sum())
                        for j in idx:                       # one case at a time (memory), weighted-mean CE over the step
                            with torch.autocast("cuda", enabled=DEV == "cuda"):
                                lg = model({m: sample(C[m][tr[j]], m) for m in mods}).float()[None]
                                loss = F.cross_entropy(lg, torch.tensor([ytr[j]], device=DEV), weight=w, reduction="sum") / wsum
                            scaler.scale(loss).backward(); tl += loss.item() * len(idx)
                        scaler.step(opt); scaler.update()
                    auc = macro_auc(yva, predict(va)); ep_used = ep + 1
                    if auc > best:
                        best, bad = auc, 0
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable}
                    else:
                        bad += 1
                    print(f"[{run} s{s} f{f}] ep{ep} loss {tl/len(tr):.3f} val {auc:.3f} best {best:.3f}  {time.time()-T0:.0f}s", flush=True)
                    if bad >= args.patience:
                        break
                model.load_state_dict(best_state, strict=False)
                rows = []
                for role, ids in (("test", te), ("inner_val", va)):
                    P = predict(ids)
                    rows += [dict(run=run, seed=s, fold=f, role=role, case_id=c, y=int(lab.loc[c, "label_3class"]), p0=q[0], p1=q[1], p2=q[2]) for c, q in zip(ids, P)]
                R = pd.DataFrame(rows); tst = R[R.role == "test"]
                msg = f"DONE {run} s{s} f{f}: val {best:.3f} test {macro_auc(tst.y.values, tst[['p0','p1','p2']].values):.3f} epochs {ep_used} lora_modules {nl}"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                R.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
                del model, opt; torch.cuda.empty_cache()
    print("all runs finished")

def stage_summary():
    sfx = "" if args.depth == "top" else "_full"
    d = pd.read_csv(os.path.join(W, f"lora{sfx}_preds.csv"), dtype={"case_id": str}); d = d[d.role == "test"]
    res = {}
    for run, g in d.groupby("run"):
        pooled = g.groupby("case_id")[["y", "p0", "p1", "p2"]].mean()
        pf = [macro_auc(x.y.values, x[["p0", "p1", "p2"]].values) for _, x in g.groupby(["seed", "fold"])]
        res[run] = dict(n_runs=len(pf), pooled_macro=macro_auc(pooled.y.values.astype(int), pooled[["p0", "p1", "p2"]].values),
                        per_class=[roc_auc_score(pooled.y.values == k, pooled[f"p{k}"].values) for k in range(3)],
                        fold_mean=float(np.mean(pf)), fold_sd=float(np.std(pf)))
        pooled.reset_index().to_csv(os.path.join(W, f"oof_lora{sfx}_{run}.csv"), index=False)
    print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(W, f"lora{sfx}_summary.json"), "w"), indent=1)

{"cache": stage_cache, "train": stage_train, "summary": stage_summary}[args.stage]()
