import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import os; os.environ["TXT"]=WORK + "/txtb"; os.environ["MC_POOL"]="eos"
src=open(SRC("models/bcmid_concepts.py")).read().split("res = {}")[0]
exec(src)
from sklearn.utils import resample
def cv_nested(X, Cs, seeds=(0,1,2)):
    Ps=[]; idx={c:i for i,c in enumerate(cs.case_id)}; chosen=[]
    for s in seeds:
        P=np.zeros((len(y),3))
        for fold,tri,vai,tec in bb.splits(bb.load_cases(), s):
            a=[idx[c] for c in tri.case_id]; v=[idx[c] for c in vai.case_id]; te=[idx[c] for c in tec.case_id]
            sc={C: macro(y[v], lr(C).fit(X[a],y[a]).predict_proba(X[v])) for C in Cs}; C=max(sc,key=sc.get); chosen.append(C)
            P[te]=lr(C).fit(X[a+v],y[a+v]).predict_proba(X[te])
        Ps.append(P)
    return np.mean(Ps,0), chosen
def ci(P, B=2000):
    r=np.random.default_rng(0); o=[]
    while len(o)<B:
        ix=r.integers(0,len(y),len(y))
        try: o.append(macro(y[ix],P[ix]))
        except ValueError: pass
    return np.percentile(o,[2.5,97.5])
feats={"concept_MG":F["mg"],"concept_US":F["us"],"concept_MG+US":np.hstack([F["mg"],F["us"]]),
       "emb_MG":R["mg"],"emb_US":R["us"],"emb_MG+US":np.hstack([R["mg"],R["us"]])}
out=[]
for n,X in feats.items():
    Cs=[0.01,0.03,0.1,0.3,1.0] if n.startswith("concept") else [0.0003,0.001,0.003,0.01]
    P,ch=cv_nested(X,Cs); lo,hi=ci(P)
    from sklearn.metrics import balanced_accuracy_score
    out.append(dict(model=n,dim=X.shape[1],macro=macro(y,P),lo=lo,hi=hi,auc_pos=roc_auc_score(y==2,P[:,2]),bal_acc=balanced_accuracy_score(y,P.argmax(1)),C_mode=max(set(ch),key=ch.count)))
    pd.DataFrame(dict(case_id=cs.case_id,y=y,p0=P[:,0],p1=P[:,1],p2=P[:,2])).to_csv(f"{WORK}/res3/oof_lr_{n}.csv",index=False)
    print(out[-1],flush=True)
pd.DataFrame(out).to_csv(WORK + "/res3/table_lr_nested.csv",index=False)
