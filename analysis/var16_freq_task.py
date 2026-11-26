import json,sys,numpy as np, glob, os, re
from scipy import signal as sg
sys.path.insert(0,'/tmp/opencode/fw')
from var_granger import fit_var_granger
ns={}
nb=json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source",[]))
for i in [2,4,6,8,10,12,14]:
    exec(compile(cellsrc(i),f"<c{i}>","exec"),ns)
H=dict(ns["HYPERPARAMS"]); H["prewhiten"]=False
manifest=ns["subject_manifest"]()
OUT="/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16_freq"
DMN=[0,1,2,13,14,15]; CEN=[3,4,5,6,7,8,9,10,11,12]
line=lambda s: print(s,flush=True)
BANDS=[("delta",(0.5,4),75),("theta",(4,8),25),("alpha",(8,13),15),("beta",(13,30),8),("gamma",(30,45),5)]
# Environment overrides (added 2026-10-15) so the low bands can be recomputed
# with the numerically nested estimator without touching the trusted dirs:
#   VAR16_RSS_MODE = nested   -> use the nested (column-zeroing) estimator
#   VAR16_BANDS    = delta,theta,alpha   -> restrict to these bands
#   VAR16_OUT      = <dir>    -> write to a different output directory
RSS_MODE=os.environ.get("VAR16_RSS_MODE","shortcut")
BANDS_SEL=[b.strip() for b in os.environ.get("VAR16_BANDS","delta,theta,alpha,beta,gamma").split(",") if b.strip()]
OUT=os.environ.get("VAR16_OUT",OUT)

def load_raw_ch(sub,se,t):
    row=manifest[(manifest.subject==sub)&(manifest.session==se)&(manifest.task==t)]
    if len(row)==0: return None
    data,ch=ns["load_fieldtrip_mat"](row.iloc[0]["path"])
    return data,ch

def channel_order(ch_labels):
    built=ns["build_roi_channels"](H["roi_definitions"],H["split_lr"])
    out={}
    for rname,chans in built.items():
        idx=ns["select_roi_channels"](ch_labels,chans)
        if idx is None: return None
        out[rname]=idx
    return out

def band_GC(data,band):
    lo,hi,p=band
    sos=sg.butter(4,[lo,hi],btype="bandpass",fs=500,output="sos")
    Xf=sg.sosfiltfilt(sos,data,axis=1)
    Xd=sg.decimate(Xf,int(500/100),axis=1,ftype="fir")
    GC,F,sg_=fit_var_granger(Xd,p,prewhiten=False,rss_mode=RSS_MODE)
    return GC

def main():
    task=sys.argv[1]
    tdir=os.path.join(OUT,task)
    os.makedirs(tdir,exist_ok=True)
    subs=sorted(set(re.match(r"(PC\d+)_ses-0\d_"+task+r"_var16\.npz",os.path.basename(fn)).group(1) for fn in glob.glob(f"/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16/PC*_ses-0[12]_"+task+"_var16.npz")))
    line(f"task={task} nsubs={len(subs)}")
    for sub in subs:
        for se in ["ses-01","ses-02"]:
            raw=load_raw_ch(sub,se,task)
            if raw is None: continue
            data,ch=raw; ci=channel_order(ch)
            if ci is None: continue
            X=data[np.sort(np.concatenate(list(ci.values())))]
            for bandname,fr,p in BANDS:
                if bandname not in BANDS_SEL: continue
                fn=os.path.join(tdir,f"{sub}_{se}_{task}_{bandname}.npz")
                if os.path.exists(fn):
                    continue
                bdat={bandname:band_GC(X,(fr[0],fr[1],p))}
                np.savez_compressed(fn,**bdat)
        line(f"{sub} done")
    line("ALL DONE")

if __name__=="__main__":
    main()