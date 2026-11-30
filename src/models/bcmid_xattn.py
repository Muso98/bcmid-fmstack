"""
Token-level fusion heads on frozen per-image FM embeddings (tok_fm_mg.npz, tok_fm_us[_fov].npz).
Heads:
  meanmax : per-modality [mean||max] pooling -> MLP -> concat           (= reference FuseHead, sanity check)
  abmil   : per-modality gated-attention MIL pooling -> concat
  xattn   : bidirectional cross-modal attention (MG tokens attend US tokens and vice versa) + gated-attention pooling
Same protocol as bcmid_baseline.py fuse stage: patient-grouped 5-fold x seeds, inner-val early stopping,
class-balanced focal loss, modality dropout. Writes oof_{tag}.csv / results_{tag}.json for bcmid_stats.py.
Usage: python bcmid_xattn.py --tok /path/to/tokens --work /path/out --head xattn --us fov --seeds 0 1 2 [--eval_drop all]
"""
import argparse, os, re, sys, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--tok", required=True); p.add_argument("--work", required=True)
p.add_argument("--head", choices=["meanmax", "abmil", "xattn", "rawmm", "rawxattn"], default="xattn")
p.add_argument("--us", choices=["full", "fov"], default="full")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--d", type=int, default=128); p.add_argument("--mod_dropout", type=float, default=0.2)
p.add_argument("--tok_dropout", type=float, default=0.1); p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--epochs", type=int, default=200); p.add_argument("--patience", type=int, default=30)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--init", type=int, default=0)  # weight-init / sampling seed offset (folds unchanged)
p.add_argument("--eval_drop", choices=["none", "all"], default="none")
a = p.parse_args()

# reuse splits / loss / metrics from the baseline so folds are identical
sys.argv = ["x", "--stage", "fuse", "--work", a.tok, "--data_root", "/tmp"]
import importlib.util
spec = importlib.util.spec_from_file_location("bb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bcmid_baseline.py"))
bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

# ---------------------------------------------------------------- tokens
def load_tok(fn, mod):
    z = np.load(fn); T = {}
    for c, f, e in zip(z["case_ids"], z["files"], z["emb"]):
        v = 0
        if mod == "mg":
            v = 1 if "MLO" in f.upper() else 0                     # view id: 0 CC, 1 MLO
        T.setdefault(str(c), []).append((e, v))
    return {c: (np.stack([e for e, _ in L]).astype(np.float32), np.array([v for _, v in L])) for c, L in T.items()}
TOK = {"mg": load_tok(f"{a.tok}/tok_fm_mg.npz", "mg"),
       "us": load_tok(f"{a.tok}/tok_fm_us{'_fov' if a.us == 'fov' else ''}.npz", "us")}
DIM = {m: next(iter(TOK[m].values()))[0].shape[1] for m in TOK}

def batch(cids, train, drop_mod=None):
    """Pad tokens. Returns dict m -> (X B x N x d, view B x N, mask B x N [True=valid]), modality presence B x 2."""
    out, pres = {}, torch.ones(len(cids), 2)
    rng = np.random
    md = np.zeros((len(cids), 2), bool)
    if train and a.mod_dropout > 0:
        dr = rng.rand(len(cids)) < a.mod_dropout
        md[dr, rng.randint(2, size=dr.sum())] = True
    if drop_mod is not None: md[:, drop_mod] = True
    for k, m in enumerate(("mg", "us")):
        Ls = []
        for c in cids:
            X, V = TOK[m].get(c, (np.zeros((0, DIM[m]), np.float32), np.zeros(0, int)))
            if train and len(X) > 1 and a.tok_dropout > 0:
                keep = rng.rand(len(X)) > a.tok_dropout
                if keep.sum() == 0: keep[rng.randint(len(X))] = True
                X, V = X[keep], V[keep]
            Ls.append((X, V))
        n = max(1, max(len(X) for X, _ in Ls))
        Xb = torch.zeros(len(cids), n, DIM[m]); Vb = torch.zeros(len(cids), n, dtype=torch.long); Mb = torch.zeros(len(cids), n, dtype=torch.bool)
        for i, (X, V) in enumerate(Ls):
            if md[i, k] or len(X) == 0: pres[i, k] = 0; continue
            Xb[i, :len(X)] = torch.from_numpy(X); Vb[i, :len(X)] = torch.from_numpy(V); Mb[i, :len(X)] = True
        out[m] = (Xb, Vb, Mb)
    return out, pres

# ---------------------------------------------------------------- heads
class GatedAttnPool(nn.Module):
    def __init__(self, d):
        super().__init__(); self.V = nn.Linear(d, d); self.U = nn.Linear(d, d); self.w = nn.Linear(d, 1)
    def forward(self, H, M):                                   # H B x N x d, M B x N
        s = self.w(torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))).squeeze(-1).masked_fill(~M, -1e4)
        A = torch.softmax(s, 1) * M.float()
        return (A[..., None] * H).sum(1), A

class TokenFusion(nn.Module):
    def __init__(self, head, d):
        super().__init__(); self.head = head
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(DIM[m]), nn.Dropout(0.2), nn.Linear(DIM[m], d), nn.GELU()) for m in ("mg", "us")})
        self.view = nn.Embedding(2, d); self.modemb = nn.Parameter(torch.zeros(2, d))
        if head == "meanmax":
            self.mm = nn.ModuleDict({m: nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.5)) for m in ("mg", "us")})
        else:
            self.pool = nn.ModuleDict({m: GatedAttnPool(d) for m in ("mg", "us")})
        if head in ("xattn", "rawxattn"):
            self.ca = nn.ModuleDict({m: nn.MultiheadAttention(d, 4, dropout=0.2, batch_first=True) for m in ("mg", "us")})
            self.ln = nn.ModuleDict({m: nn.LayerNorm(d) for m in ("mg", "us")})
            self.ff = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.3), nn.Linear(2 * d, d)) for m in ("mg", "us")})
        self.drop = nn.Dropout(0.5); self.out = nn.Linear(2 * d, 3)
        if head.startswith("raw"):   # reference FuseHead branch on raw [mean||max] (+ optional cross-attention residual branch)
            self.rawp = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(2 * DIM[m]), nn.Linear(2 * DIM[m], 256), nn.GELU(), nn.Dropout(0.5)) for m in ("mg", "us")})
            self.alpha = nn.Parameter(torch.zeros(1))          # gate on the attention branch, starts closed
            self.out = nn.Linear(512 + (2 * d if head == "rawxattn" else 0), 3)

    def raw_feats(self, B, pres):
        fs = []
        for k, m in enumerate(("mg", "us")):
            X, _, Mk = B[m]; Mk = Mk & (pres[:, k:k + 1] > 0)
            n = Mk.sum(1, keepdim=True).clamp(min=1)
            mean = (X * Mk[..., None]).sum(1) / n
            mx = X.masked_fill(~Mk[..., None], -1e4).max(1).values * Mk.any(1, keepdim=True).float()
            fs.append(self.rawp[m](torch.cat([mean, mx], 1)) * pres[:, k:k + 1])
        return torch.cat(fs, 1)

    def forward(self, B, pres):
        if self.head == "rawmm":
            return self.out(self.raw_feats(B, pres))
        if self.head == "rawxattn":
            self.head = "xattn"; g = self.attn_feats(B, pres); self.head = "rawxattn"
            return self.out(torch.cat([self.raw_feats(B, pres), torch.tanh(self.alpha) * g], 1))
        return self.out(self.drop(self.attn_feats(B, pres)))

    def attn_feats(self, B, pres):
        H, M = {}, {}
        for k, m in enumerate(("mg", "us")):
            X, V, Mk = B[m]
            h = self.proj[m](X) + self.modemb[k]
            if m == "mg": h = h + self.view(V)
            H[m], M[m] = h, Mk & (pres[:, k:k + 1] > 0)
        if self.head == "xattn":
            Hn = {}
            for m, o in (("mg", "us"), ("us", "mg")):
                has_o = M[o].any(1)                              # only attend if the other modality is present
                kpm = ~M[o].clone(); kpm[~has_o, 0] = False      # avoid all-masked rows (output zeroed below)
                c, _ = self.ca[m](self.ln[m](H[m]), self.ln[o](H[o]), self.ln[o](H[o]), key_padding_mask=kpm)
                h = H[m] + c * has_o[:, None, None].float()
                Hn[m] = h + self.ff[m](h)
            H = Hn
        feats = []
        for k, m in enumerate(("mg", "us")):
            Mk = M[m]; pk = pres[:, k:k + 1]
            if self.head == "meanmax":
                n = Mk.sum(1, keepdim=True).clamp(min=1)
                mean = (H[m] * Mk[..., None]).sum(1) / n
                mx = H[m].masked_fill(~Mk[..., None], -1e4).max(1).values.clamp(min=-1e3) * (Mk.any(1, keepdim=True)).float()
                f = self.mm[m](torch.cat([mean, mx], 1))
            else:
                f, _ = self.pool[m](H[m], Mk)
            feats.append(f * pk)
        return torch.cat(feats, 1)

# ---------------------------------------------------------------- train / eval
def predict(net, cids, drop_mod=None):
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(cids), 64):
            B, pres = batch(cids[i:i + 64], False, drop_mod); P.append(torch.softmax(net(B, pres), 1).numpy())
    return np.concatenate(P)

def macro(y, P):
    try: return roc_auc_score(y, P, multi_class="ovr", average="macro")
    except ValueError: return 0.0

cases = bb.load_cases()
tag = f"tok_{a.head}_us{a.us}_md{a.mod_dropout}_td{a.tok_dropout}" + (f"_init{a.init}" if a.init else "")
drops = {"both": None} if a.eval_drop == "none" else {"both": None, "dropus": 1, "dropmg": 0}
oof = {k: [] for k in drops}; summary = []
for seed in a.seeds:
    for fold, tri, vai, tec in bb.splits(cases, seed):
        torch.manual_seed(seed * 100 + fold + 7919 * a.init); np.random.seed(seed * 100 + fold + 7919 * a.init)
        net = TokenFusion(a.head, a.d); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
        counts = torch.tensor(np.bincount(tri.y, minlength=3), dtype=torch.float)
        ctr, ytr = tri.case_id.tolist(), torch.tensor(tri.y.values)
        best, state, pat = -1, None, 0
        for ep in range(a.epochs):
            net.train(); perm = np.random.permutation(len(ctr))
            for i in range(0, len(perm), a.bs):
                j = perm[i:i + a.bs]; B, pres = batch([ctr[t] for t in j], True)
                loss = bb.focal_cb_loss(net(B, pres), ytr[j], counts); opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            auc = macro(vai.y.values, predict(net, vai.case_id.tolist()))
            if auc > best: best, pat, state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                pat += 1
                if pat >= a.patience: break
        net.load_state_dict(state)
        for k, dm in drops.items():
            P = predict(net, tec.case_id.tolist(), dm)
            oof[k].append(pd.DataFrame(dict(case_id=tec.case_id.values, y=tec.y.values, p0=P[:, 0], p1=P[:, 1], p2=P[:, 2], seed=seed, fold=fold)))
        P = oof["both"][-1][["p0", "p1", "p2"]].values
        summary.append(dict(**bb.metrics(tec.y.values, P), seed=seed, fold=fold, inner_val_auc=best, epochs=ep + 1))
        print(summary[-1], flush=True)
os.makedirs(a.work, exist_ok=True); bb.args.work = a.work
for k in drops:
    bb.save_results(tag + ("" if k == "both" else f"_{k}"), oof[k], summary)
