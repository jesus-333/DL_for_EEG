# Regenerates fig_single_channel_data.tex (needs mne, scipy).
# Usage: python make_single_channel_data.py fig_single_channel_data.tex
import numpy as np, mne, sys, warnings
warnings.filterwarnings("ignore")
from scipy.optimize import least_squares
m = mne.channels.make_standard_montage("standard_1005")
pos = m.get_positions()["ch_pos"]; R=np.array(list(pos.values()))
s=least_squares(lambda x: np.linalg.norm(R-x[:3],axis=1)-x[3], np.r_[R.mean(0),0.09]).x; o=s[:3]
P={n:(v-o)/np.linalg.norm(v-o) for n,v in pos.items()}
mont=["Fz","FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6","CP3","CP1","CPz","CP2","CP4","P1","Pz","P2","POz"]
v64=["Fp1","Fpz","Fp2","AF7","AF3","AFz","AF4","AF8","F7","F5","F3","F1","Fz","F2","F4","F6","F8","FT7","FC5","FC3","FC1","FCz","FC2","FC4","FC6","FT8","T7","C5","C3","C1","Cz","C2","C4","C6","T8","TP7","CP5","CP3","CP1","CPz","CP2","CP4","CP6","TP8","P7","P5","P3","P1","Pz","P2","P4","P6","P8","PO7","PO3","POz","PO4","PO8","O1","Oz","O2"]
kappa,b=8.0,2.0; u=P["FC5"]
sc={n:kappa*u@P[n] for n in mont}; den=np.exp(b)+sum(np.exp(v) for v in sc.values())
A={n:np.exp(v)/den for n,v in sc.items()}
def topo(n):
    p=P[n]; th=np.arccos(np.clip(p[2],-1,1)); ph=np.arctan2(p[1],p[0]); r=th/(np.pi/2)
    return r*np.cos(ph), r*np.sin(ph)
amax=max(A.values())
out=[]
out.append("% Auto-generated coordinates: MNE standard_1005, azimuthal equidistant projection of p_c (nose up).")
out.append("%% kappa = %.1f, b = %.1f, virtual electrode FC5, real montage = BCI IV 2a (22 ch)."%(kappa,b))
out.append("\\def\\virtlist{"+",".join("%.3f/%.3f"%topo(n) for n in v64 if n not in mont and n!="FC5")+"}")
out.append("\\def\\montlist{"+",".join("%.3f/%.3f/%s/%d"%(*topo(n),n,round(100*A[n]/amax)) for n in mont)+"}")
top=sorted(mont,key=lambda n:-A[n])[:6]
out.append("\\def\\linklist{"+",".join("%.3f/%.3f/%.2f"%(*topo(n),0.3+2.7*A[n]/amax) for n in top)+"}")
out.append("\\def\\tx{%.3f}\\def\\ty{%.3f}"%topo("FC5"))
out.append("\\def\\barlist{"+",".join("%d/%s/%.3f"%(i,n,A[n]) for i,n in enumerate(top))+"}")
rows=[]
for n in top:
    c=u@P[n]; rows.append("%s & %.1f & %.3f & %.2f & %.3f \\\\"%(n,np.degrees(np.arccos(c)),c,sc[n],A[n]))
gamma=np.exp(b)/den; rest=1-gamma-sum(A[n] for n in top)
out.append("\\def\\tablerows{"+"\n".join(rows)+"\n\\midrule\nother 16 channels & -- & -- & -- & %.3f \\\\\nnull & -- & -- & $b_q=%.2f$ & $\\gamma_q=%.4f$ \\\\}"%(rest,b,gamma))
out.append("\\def\\gammaval{%.4f}"%gamma)
out.append("\\def\\neff{%.1f}"%(1/sum((a/(1-gamma))**2 for a in A.values())))
open(sys.argv[1],"w").write("\n".join(out)+"\n")
