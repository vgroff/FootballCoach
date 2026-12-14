import json,sys,collections,statistics as st,random
R=json.load(open(sys.argv[1])); RW=dict(goal=4,saved=-1,dispossessed=-2,miss=-2.3,offside=-2,timeout=-3)
G=lambda l:[float(x is not None and x[0]=="goal") for x in l]; V=lambda l:[RW.get(x[0],-2) if x else -2 for x in l]
m=lambda l:sum(l)/len(l) if l else float("nan")
def boot(f,ms,n=400):
    q=random.Random(0); v=sorted(f([q.choice(ms) for _ in ms]) for _ in range(n)); return f"{f(ms):.1f} [{v[int(.025*n)]:.1f},{v[int(.975*n)]:.1f}]"
for arm in ("training","viewer"):
    T=[t for t in R if t["arm"]==arm]; rows=[r for t in T for r in t["rows"]]; on=[r for r in rows if "pas" in r]
    print(f"\n== {arm}: matches {len(T)} goal {100*m([t['outcome']=='goal' for t in T]):.1f}  states {len(rows)} onside {len(on)}; matches with an onside state {sum(any('pas' in r for r in t['rows']) for t in T)}")
    print("own1 vs own (should agree)",round(100*m([m(G(r['own1'])) for r in on]),1),round(100*m([m(G(r['own'])) for r in on]),1))
    print("average best-of-10 pass, fresh seeds: netB",round(100*m([m(G(r['pas'])) for r in on]),1)," rulesB",round(100*m([m(G(r['pas_r'])) for r in on]),1), " own when B offside",round(100*m([m(G(r['own'])) for r in rows if 'pas' not in r]),1))
    # user's naive: played outcome vs any of 10 one-shot passes; control: any of 10 own retries
    MS=[[r for r in t["rows"] if "pas" in r] for t in T]; MS=[x for x in MS if x]
    ng=[(t,[r for r in t["rows"] if "pas" in r]) for t in T if t["outcome"]!="goal"]; ng=[x for x in ng if x[1]]
    print("non-goal matches w/ onside state",len(ng),": >=1 goal in 10 one-shot passes at FIRST onside state",round(100*m([any(G([c[0] for c in x[1][0]["s1"]])) for x in ng])),"% ; own play x10:",round(100*m([any(G(x[1][0]["own1"])) for x in ng])),"%")
    # selection with stage1 only; estimate on fresh seeds
    for th in (0,.2,.4):
        sel=[r for r in on if m(G(r["s1"][r["best"]]))-m(G(r["own1"]))>th]
        if sel: print(f" stage1 pass ahead by >{th}: {len(sel)}/{len(on)} states; fresh: own {100*m([m(G(r['own'])) for r in sel]):.1f} pass {100*m([m(G(r['pas'])) for r in sel]):.1f} pass+rulesB {100*m([m(G(r['pas_r'])) for r in sel]):.1f}  kinds {dict(collections.Counter(r['kind'] for r in sel))}")
    # game-level: pass at first state where stage1 says so by >.2 ; else network
    for k,lab in (("pas","netB"),("pas_r","rulesB")):
      for th in (.2,.4):
        games=[]
        for t in T:
            g=next((r for r in t["rows"] if "pas" in r and m(G(r["s1"][r["best"]]))-m(G(r["own1"]))>th),None)
            games.append(0 if g is None else 100*(m(G(g[k]))-m(G(g["own"]))))
        print(f"  improved games ({lab}, trigger>{th}): goal-rate change per match {boot(m,games)} pts, triggered {100*m([x!=0 for x in games]):.0f}%")
    rc=lambda k:100*m([m([bool(x and x[2]) for x in r[k]]) for r in on]); print("B receives after pass: netB",round(rc("pas")),"rulesB",round(rc("pas_r")),"; B touches in own play",round(rc("own"),1))
    gr=lambda k:[y for r in on for x,y in zip(r[k],G(r[k])) if x and x[2]]; print("goal | B received: netB",round(100*m(gr("pas"))),len(gr("pas")),"rulesB",round(100*m(gr("pas_r"))))
    fo=collections.Counter(x[0] if x else "notplayed" for r in on for x in r["pas"]); n=sum(fo.values()); print("pass outcomes",{k:round(100*v/n) for k,v in fo.most_common()})
    # critic calibration
    vb=[(r["v"],m(V(r["own"]))) for r in on if r["v"] is not None]; print("critic before: predicted",round(m([a for a,_ in vb]),2),"actual",round(m([b for _,b in vb]),2))
    va=[(x[4],v) for r in on for x,v in zip(r["pas"],V(r["pas"])) if x and x[4] is not None]; print("critic right after the pass: predicted",round(m([a for a,_ in va]),2),"actual",round(m([b for _,b in va]),2),len(va))
    good=[(x[4],v) for r in on if m(G(r["pas"]))>=.6 for x,v in zip(r["pas"],V(r["pas"])) if x and x[4] is not None]; print("   on passes scoring >=60%: predicted",round(m([a for a,_ in good]),2),"actual",round(m([b for _,b in good]),2),len(good))
