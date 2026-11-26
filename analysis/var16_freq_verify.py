import glob, os, re, json, sys, numpy as np
import pandas as pd
from scipy import stats as st
task=sys.argv[1] if len(sys.argv)>1 else "rest"
FREQ=f"/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16_freq/{task}"
DMN=[0,1,2,13,14,15]; CEN=[3,4,5,6,7,8,9,10,11,12]
off=np.where(~np.eye(16,dtype=bool))
BANDS=["delta","theta","alpha","beta","gamma"]
BLOCKS={"DMN->DMN":(DMN,DMN),"DMN->CEN":(DMN,CEN),"CEN->DMN":(CEN,DMN),"CEN->CEN":(CEN,CEN)}
line=lambda s: print(s,flush=True)
subs=sorted(set(re.match(r"(PC\d+)_ses-0\d_\w+_\w+\.npz",os.path.basename(fn)).group(1) for fn in glob.glob(FREQ+"/*.npz")))
def get(sub,se,b):
    fn=os.path.join(FREQ,f"{sub}_{se}_{task}_{b}.npz")
    return np.load(fn)[b] if os.path.exists(fn) else None

# --- full FDR: all 4 blocks x 5 bands, DMN->CEN pre-specified retained ---
rows=[]
for sub in subs:
    for b in BANDS:
        g1=get(sub,"ses-01",b); g2=get(sub,"ses-02",b)
        if g1 is None or g2 is None: continue
        t1=np.percentile(np.abs(g1[off]),80); t2=np.percentile(np.abs(g2[off]),80)
        for bk,(src,dst) in BLOCKS.items():
            rows.append(dict(subject=sub,band=b,block=bk,
                d1=float((np.abs(g1[np.ix_(src,dst)])>=t1).mean()),
                d2=float((np.abs(g2[np.ix_(src,dst)])>=t2).mean())))
D=pd.DataFrame(rows)
line(f"=== Wilcoxon {task}: 4 blocks x 5 bands, FDR across all 20 ===")
res=[]
for bk in BLOCKS:
    for b in BANDS:
        s=D[(D.block==bk)&(D.band==b)]; x=(s.d2-s.d1).to_numpy(float)
        if len(x)<10: continue
        w=st.wilcoxon(x)
        res.append((bk,b,float(x.mean()),float(w.pvalue)))
pv=np.array([r[3] for r in res]); q=st.false_discovery_control(pv)
for (bk,b,m,p),qv in zip(res,q):
    flag="*" if qv<0.05 else ""
    print(f"  {bk:8s} {b:6s} mean={m:+.4f} p={p:.4f} q={qv:.4f} {flag}")

# --- gamma MEQ30 single-feature prediction: robustness (LOO + bootstrap) ---
line("\n=== gamma DMN->CEN delta -> MEQ30_MEAN robustness ===")
ns={}; nb=json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source",[]))
for i in [2,4,6,8,10,12,14,16]:
    exec(compile(cellsrc(i),f"<c{i}>","exec"),ns)
scores=ns["load_scores"]()
b="gamma"
s=D[(D.block=="DMN->CEN")&(D.band==b)]
for out in ["MEQ30_MEAN","EDI_TWO","ASC11_COMPOSITE_BLISSFUL_UNITY"]:
    common=scores[["subject",out]].dropna()
    subj=list(set(s.subject)&set(common.subject)); subj.sort()
    y=common.set_index("subject").loc[subj,out].astype(float).values
    x=(s.set_index("subject").loc[subj,"d2"]-s.set_index("subject").loc[subj,"d1"]).to_numpy(float)
    ok=np.isfinite(y)&np.isfinite(x)
    r=float(np.corrcoef(x[ok],y[ok])[0,1])
    rng=np.random.default_rng(123)
    pt=np.array([np.corrcoef(x[ok],rng.permutation(y[ok]))[0,1] for _ in range(1000)])
    pp=float((np.abs(pt)>=abs(r)).mean())
    # LOO leave-subject-out
    loo=[]
    for i in np.where(ok)[0]:
        m_local=np.ones(ok.sum(),bool); m_local[np.argwhere((np.arange(ok.sum()))==np.where(ok)[0].tolist().index(i))[0][0]]=False if False else True
    loo=[]
    idx=np.where(ok)[0]
    for k in range(len(idx)):
        mk=np.ones(len(idx),bool); mk[k]=False
        rk=float(np.corrcoef(x[idx][mk],y[idx][mk])[0,1])
        loo.append(rk)
    loo=np.array(loo); drop2=[]
    for k in list(range(len(idx))):
        for l in list(range(k+1,len(idx))):
            mk=np.ones(len(idx),bool); mk[[k,l]]=False
            drop2.append(np.corrcoef(x[idx][mk],y[idx][mk])[0,1])
    drop2=np.array(drop2)
    bt=[]
    for _ in range(2000):
        i=rng.integers(0,len(idx),len(idx))
        bt.append(np.corrcoef(x[idx][i],y[idx][i])[0,1])
    bt=np.array(bt)
    print(f"  {out:32s} r={r:+.3f} perm_p={pp:.4f} LOO_r={loo.mean():+.3f} (min {loo.min():+.3f}, max {loo.max():+.3f}) | drop2 95%CI=[{np.percentile(drop2,2.5):+.3f},{np.percentile(drop2,97.5):+.3f}]")
    print(f"     bootstrap median={np.median(bt):+.3f} 95%CI=[{np.percentile(bt,2.5):+.3f},{np.percentile(bt,97.5):+.3f}] frac<0={100*(bt<0).mean():.0f}%")
line("done")