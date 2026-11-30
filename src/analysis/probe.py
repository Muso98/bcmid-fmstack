import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import re,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
def agg(ids,E,key):
    df=pd.DataFrame(E); df["k"]=[key(i) for i in ids]; g=df.groupby("k"); return pd.DataFrame(np.concatenate([g.mean().values,g.max().values],1),index=g.mean().index)
z=np.load(WORK + "/ext/ext_kau_mg.npz"); pid=lambda i: re.match(r"^\d+_(BC\d+)",i.split("|")[1]).group(1)
X=agg(z["ids"],z["emb"],pid); lm={"BIRAD1":0,"Birad3":1,"Birad4":2,"Birad5":2}
y=pd.Series({pid(i):lm[i.split("|")[0]] for i in z["ids"]}).loc[X.index].values
clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=3000,class_weight="balanced"))
P=cross_val_predict(clf,X.values,y,cv=5,method="predict_proba")
print("KAU in-domain probe macro",np.mean([roc_auc_score(y==k,P[:,k]) for k in range(3)]),"pos",roc_auc_score(y==2,P[:,2]))
z=np.load(WORK + "/ext/ext_busbra_us.npz"); meta=pd.read_csv(WORK + "/ext/bus_data.csv").set_index("ID")
X=agg(z["ids"],z["emb"],lambda i: meta.loc[i[:-4],"Case"]); cm=meta.groupby("Case").agg(b=("BIRADS","max"),p=("Pathology","first"))
yp=(cm.loc[X.index,"p"]=="malignant").astype(int).values
P=cross_val_predict(clf,X.values,yp,cv=5,method="predict_proba")[:,1]
print("BUS-BRA in-domain probe malignancy",roc_auc_score(yp,P))
