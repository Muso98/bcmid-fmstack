import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import numpy as np, json, pandas as pd
from sklearn.metrics import roc_auc_score
P=json.load(open(WORK + "/txtb/prompts.json")); pj=np.load(WORK + "/txtb/mc_proj.npz"); mt=np.load(WORK + "/txtb/mc_text.npz"); st=np.load(WORK + "/txtb/sig_text.npz")
Wi,bi=pj["image_projection__projection__weight"],pj["image_projection__projection__bias"]; Wt,bt=pj["text_projection__projection__weight"],pj["text_projection__projection__bias"]
n=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
cases=pd.read_csv(WORK + "/tok/cases.csv",dtype=str); cases["y"]=cases.birads.astype(int).map({1:0,2:0,0:1,3:1,4:2,5:2,6:2})
y=cases.set_index("case_id").y
def zs(mod,T,tok,P):
    z=np.load(f"{WORK}/tok/tok_fm_{tok}.npz"); I=z["emb"]
    I=n(I@Wi.T+bi) if mod=="mg" else n(I)
    S=I@n(T).T                         # images x prompts
    df=pd.DataFrame(S); df["c"]=z["case_ids"]; G=df.groupby("c").max(); yy=y.loc[G.index].values
    out={}
    for c in dict.fromkeys(p["concept"] for p in P):
        pos=[i for i,p in enumerate(P) if p["concept"]==c and p["pol"]==1]; neg=[i for i,p in enumerate(P) if p["concept"]==c and p["pol"]==0]
        sc=G[pos].mean(1)-G[neg].mean(1); out[c]=roc_auc_score(yy==2,sc)
    return out
for pool in ("cls","mean","eos"):
    T=mt[pool]@Wt.T+bt; r=zs("mg",T,"mg",P["mg"]); print("MG",pool,{k:round(v,2) for k,v in r.items()})
r=zs("us",st["emb"],"us",P["us"]); print("US",{k:round(v,2) for k,v in r.items()})
