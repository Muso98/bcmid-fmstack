import cv2, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; G=os.environ.get("BCMID_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work"))+"/gc/gradcam/"; Z=np.load(G+"cams.npz")
def raw(c,f): return cv2.cvtColor(cv2.imread(f"{G}{c}_{c}_{f}_raw.png"),cv2.COLOR_BGR2GRAY)
def mg_mask(g):
    m=(g>12).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(m); k=1+np.argmax(st[1:,4]); m=(l==k).astype(np.uint8)
    return cv2.erode(m,np.ones((25,25),np.uint8))
def us_box(g):
    b=cv2.GaussianBlur(g,(5,5),0)>18
    rows=np.where(b.mean(1)>0.5)[0]; y0,y1=rows.min(),rows.max()
    cols=np.where(b[y0:y1].mean(0)>0.85)[0]; x0,x1=cols.min(),cols.max()
    m=np.zeros_like(g,bool); m[y0:y1,x0:x1]=True; return x0,y0,x1-x0,y1-y0,m
def prep(c,f):
    g=raw(c,f); cam=Z[f"{c}|{c}_{f}"].copy()
    if f.startswith("US"):
        x,y,w,h,m=us_box(g); m=cv2.erode(m.astype(np.uint8),np.ones((7,7),np.uint8)); cam=cv2.GaussianBlur(cam*m,(0,0),10)
        g,cam=g[y:y+h,x:x+w],cam[y:y+h,x:x+w]
    else:
        m=mg_mask(g); cam=cv2.GaussianBlur(cam*m,(0,0),18)
        ys,xs=np.where(m>0); g,cam=g[ys.min():ys.max(),xs.min():xs.max()],cam[ys.min():ys.max(),xs.min():xs.max()]
    cam=cam/(cam.max()+1e-8); return g,cam
def show(ax,g,cam=None,thr=0.35):
    ax.imshow(g,cmap="gray",vmin=0,vmax=255)
    if cam is not None:
        a=np.clip((cam-thr)/(1-thr),0,1)*0.65
        rgba=plt.cm.jet(cam); rgba[...,3]=a; ax.imshow(rgba)
        ax.contour(cam,levels=[0.6],colors="white",linewidths=0.7)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
if __name__=="__main__":
    for c,f in [("2829y16","L_MLO_1"),("2829y16","US_L_1"),("1019y18","L_MLO_2"),("1893y11","US_R_1")]:
        g,cam=prep(c,f); fig,ax=plt.subplots(1,2,figsize=(6,4)); show(ax[0],g); show(ax[1],g,cam); plt.savefig(f"t_{c}_{f}.png",dpi=90,bbox_inches="tight"); plt.close()
