import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S1,S2,S3="#2a78d6","#eb6834","#1baf7a"; INK="#0b0b0b"; INK2="#52514e"; GRID="#e4e3df"
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.edgecolor":INK2,"axes.labelcolor":INK,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,
  "axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,"lines.linewidth":2})
A=json.load(open("expA.json")); C=json.load(open("../dense_limit/path.json"))
fig,axs=plt.subplots(1,3,figsize=(9.6,2.9),sharey=True)
for ax,(kind,q,title) in zip(axs,[("lin","1","$f(k)=k$"),("sq","2","$f(k)=k^2$"),("c3","3",r"$f(k)=\binom{k}{3}$")]):
    cm=[r["mu"] for r in C[q]]; cd=[r["damage"] for r in C[q]]
    ax.plot(cm,cd,color=INK2,lw=1.2,ls="--",label="dense limit")
    for N,col in [(60,S1),(120,S2)]:
        rows=sorted(A[f"{N}_{kind}"],key=lambda r:r["mu"])
        ax.plot([r["mu"] for r in rows],[r["d"] for r in rows],color=col,marker="o",ms=3,label=f"$G({N},1/2)$")
    ax.set_xscale("log"); ax.set_title(title,fontsize=9); ax.set_xlabel(r"normalised alarm price $\bar\lambda$"); ax.set_xlim(0.3,40)
axs[0].set_ylabel("pairs disconnected"); axs[2].legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig("../paper/fig_pilot_path.pdf"); plt.close(fig)
B=json.load(open("expB.json"))
Ns=sorted(set(r["N"] for r in B))
gap=[np.mean([ (1-1/12)-r["Jopt"] for r in B if r["N"]==N]) for N in Ns]
gr=[np.mean([ r["Jrand_same_shape"]-r["Jopt"] for r in B if r["N"]==N]) for N in Ns]
fig,ax=plt.subplots(figsize=(4.8,2.9))
ax.plot(Ns,gap,color=S1,marker="o",ms=4,label="dense-limit value $-$ optimum")
ax.plot(Ns,gr,color=S2,marker="o",ms=4,label="random vertices, same block sizes $-$ optimum")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$N$"); ax.set_ylabel(r"objective gap ($J/\binom{N}{2}$)")
ax.set_title(r"Selection gain, $f(k)=k^2$, $\bar\lambda=6$, $G(N,1/2)$",fontsize=9)
ax.legend(frameon=False,fontsize=7.5)
fig.tight_layout(); fig.savefig("../paper/fig_selection.pdf"); plt.close(fig)
sl=np.polyfit(np.log(Ns),np.log(gap),1)[0]; print("gap vs N slope",round(sl,3), list(zip(Ns,np.round(gap,4))))
for k in ["60_lin","120_lin"]:
    print(k,[(round(r["mu"],2),round(r["d"],3),r["parts"][:4]) for r in sorted(A[k],key=lambda r:r["mu"])])
