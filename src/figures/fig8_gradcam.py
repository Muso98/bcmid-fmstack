import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from gradcam_render import *
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
R=[("2829y16","L_MLO_1","US_L_2","BI-RADS 5","0.96","0.81","0.85","De novo spiculated mass, left upper-outer quadrant (US 35 × 17 mm)"),
   ("1019y18","L_MLO_2","US_L_1","BI-RADS 5","0.99","0.90","0.85","Spiculated lesion with distortion, left upper-outer quadrant (US 27 mm)"),
   ("1893y11","R_CC_1","US_R_1","BI-RADS 4","0.99","0.96","0.64","(not in archive) — MG map on a linear scar marker; US map next to calliper marks")]
fig=plt.figure(figsize=(11,12.2))
gs=fig.add_gridspec(len(R)*2+2,4,height_ratios=[0.07]+[0.2,1]*len(R)+[0.05],width_ratios=[0.72,0.72,1,1],hspace=0.06,wspace=0.04)
for r,(c,mg,us,br,ps,pm,pu,txt) in enumerate(R):
    h=fig.add_subplot(gs[2*r+1,:]); h.axis("off")
    h.text(0,0.72,f"({'abc'[r]})  Case {c} · {br}",fontsize=10.5,weight="bold",va="center")
    h.text(0.36,0.72,f"FM-Stack p(positive) = {ps}   ·   MG branch {pm}   ·   US branch {pu}",fontsize=9.5,va="center",color="#333")
    h.text(0,0.18,("Report: " if not txt.startswith("(") else "Report ")+txt,fontsize=9,va="center",color="#555",style="italic")
    for j,(f,ov) in enumerate([(mg,False),(mg,True),(us,False),(us,True)]):
        ax=fig.add_subplot(gs[2*r+2,j]); g,cam=prep(c,f); show(ax,g,cam if ov else None)
        ax.text(0.02,0.98,f.split("_")[0]+" "+f.split("_")[1] if not f.startswith("US") else "US "+f.split("_")[1],transform=ax.transAxes,color="white",fontsize=8,va="top")
for j,t in enumerate(["Mammography","MG + Grad-CAM","Ultrasound","US + Grad-CAM"]):
    a=fig.add_subplot(gs[0,j]); a.axis("off"); a.text(0.5,0.3,t,ha="center",fontsize=10.5,weight="bold")
cax=fig.add_subplot(gs[-1,1:3]); import numpy as np
g=np.linspace(0,1,256)[None]; rgba=plt.cm.jet(g); rgba[...,3]=np.clip((g-0.35)/0.65,0,1)*0.65+0.0
cax.imshow(np.ones((1,256,3))*0.5,aspect="auto",extent=[0,1,0,1]); cax.imshow(rgba,aspect="auto",extent=[0,1,0,1])
cax.set_yticks([]); cax.set_xticks([0,0.35,0.6,1]); cax.set_xticklabels(["0","0.35","0.6 (contour)","1"],fontsize=8)
cax.set_xlabel("Normalised Grad-CAM contribution to the true-class logit",fontsize=8.5)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"results","figures","fig8_gradcam.png"),dpi=300,bbox_inches="tight")
