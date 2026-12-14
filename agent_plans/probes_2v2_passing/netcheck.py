"""Whole matches, all players on one checkpoint: goals, passes received, who scores. usage: netcheck.py PROCS N ckpt [ckpt...]"""
import collections,multiprocessing as mp,sys,traceback
import numpy as np
import passval4, handover as H
from passval4 import ARMS
ARMS["hard"]=dict(ARMS["training"],tier_a="championship",tier_b="premier_league",tier_def="premier_league")
def job(a):
    ck,arm,seeds=a
    try:
        import torch
        H.CK="/".join(ck.replace("\\","/").split("/")[-2:]); L=[]
        for s in seeds:
            d,lp,m,tr=H.setup(arm,s); L.append(dict(c=lp,n=0,rec=False,done=False,res=None,tag=lambda p,f:""))
        torch.manual_seed(seeds[0]); H.run_batch(L,tr)
        return ck,arm,[(f["res"][0],f["res"][1],f["c"].match.ball.last_touched_by_player_id) for f in L]
    except Exception: return traceback.format_exc()
if __name__=="__main__":
    P,N=int(sys.argv[1]),int(sys.argv[2]); R=collections.defaultdict(list)
    jobs=[(c,a,list(range(60000+i,60000+i+40))) for c in sys.argv[3:] for a in ("training","hard","viewer") for i in range(0,N,40)]
    with mp.get_context("spawn").Pool(P) as p:
        for r in p.imap_unordered(job,jobs):
            if isinstance(r,str): print(r); continue
            R[r[0],r[1]]+=r[2]
    for (c,a),z in sorted(R.items()):
        g=np.array([x[0]=="goal" for x in z]); b=np.array([x[1] for x in z]); oc=collections.Counter(x[0] for x in z)
        print(f"{c:48s} {a:9s} n={len(z)} goal {100*g.mean():.1f}+-{100*(g.mean()*(1-g.mean())/len(z))**.5:.1f}  B had the ball {100*b.mean():.1f}%  goals with B involved {100*(g&b).mean():.1f}%  goal|B had it {100*g[b].mean() if b.any() else float('nan'):.0f}  ",{k:round(100*v/len(z),1) for k,v in oc.most_common() if k!="goal"})
