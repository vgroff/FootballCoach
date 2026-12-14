import json,sys,numpy as np,collections
R=json.load(open(sys.argv[1])); RW=dict(goal=4,saved=-1,dispossessed=-2,miss=-2.3,offside=-2,timeout=-3)
g=lambda l:np.mean([x is not None and x[0]=="goal" for x in l])
for arm in ("training","viewer"):
    on=[r for t in R if t["arm"]==arm for r in t["rows"] if "pas" in r]
    P=[];A=[];K=[];rec=[];cp=[];ca=[]
    for r in on:
        for z,c in zip(r["s1"],r["cands"]):
            q=[(x[4],RW[x[0]]*.99**(x[5]/6),x[2]) for x in z if x and x[4] is not None]
            for a in q: P.append(a[0]);A.append(a[1]);rec.append(a[2]);K.append(c["kind"])
            if len(q)>=5: cp.append(np.mean([a[0] for a in q])-0); ca.append((id(r),np.mean([a[1] for a in q])))
    P,A,K,rec=map(np.array,(P,A,K,rec))
    print(f"\n== {arm} ALL tried passes (unselected, discounted): predicted {P.mean():.2f} actual {A.mean():.2f} n={len(P)}; received: pred {P[rec].mean():.2f} act {A[rec].mean():.2f} ({rec.mean()*100:.0f}%); not received: pred {P[~rec].mean():.2f} act {A[~rec].mean():.2f}")
    for k in sorted(set(K)): print("   ",k,round(P[K==k].mean(),2),round(A[K==k].mean(),2))
    # within-state ranking
    by=collections.defaultdict(list)
    for p,(i,a) in zip(cp,ca): by[i].append((p,a))
    cs=[np.corrcoef(np.array(v).T)[0,1] for v in by.values() if len(v)>=5 and np.std([x[1] for x in v])>0 and np.std([x[0] for x in v])>0]
    print("   within-state corr critic vs actual across passes: median",round(np.median(cs),2)); 
    q=np.quantile(P,[0,.2,.4,.6,.8,1]); print("   calibration by predicted quintile:",[(round(P[(P>=a)&(P<=b)].mean(),2),round(A[(P>=a)&(P<=b)].mean(),2)) for a,b in zip(q,q[1:])])
    sc=np.array([g(r["s1"][r["best"]])-g(r["own1"]) for r in on]); good=sc>.4
    print("   features good-pass states vs rest (median):")
    for f in ("t","a_goal","b_goal","a_def","b_def","d_goal","beyond","v"):
        x=np.array([r[f] for r in on]); print(f"     {f:8s} {np.median(x[good]):6.2f} {np.median(x[~good]):6.2f}")
    d=np.array([g(r["pas"])-g(r["own"]) for r in on]); ad=np.array([r["a_def"] for r in on]); ag=np.array([r["a_goal"] for r in on])
    for lo,hi in ((0,2),(2,4),(4,8),(8,30)):
        s=(ad>=lo)&(ad<hi); print(f"     defender {lo}-{hi} m from A: n={s.sum()} own {100*np.mean([g(r['own']) for r,k in zip(on,s) if k]):.0f} best pass {100*np.mean([g(r['pas']) for r,k in zip(on,s) if k]):.0f} rulesB {100*np.mean([g(r['pas_r']) for r,k in zip(on,s) if k]):.0f}")
    print("   strong examples (stage1>.4 & fresh >=.25 ahead):",int((good&(d>=.25)).sum()),"of",len(on))
    big=sorted(zip(d*good,range(len(on))),reverse=True)[:5]
    for dd,i in big: r=on[i]; print("     seed",r["seed"],"t",r["t"],r["kind"],"own",round(g(r["own"]),2),"pass",round(g(r["pas"]),2),r["pos"],r["cands"][r["best"]]["aim"])
