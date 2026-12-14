"""Teacher variants on stored states (single process): value, tolerance to aim error, label repeatability. usage: learn.py S N"""
import json,math,sys,time,numpy as np,torch
S,N=sys.argv[1],int(sys.argv[2]); sys.path.insert(0,S); torch.set_num_threads(6)
import passmodel as PM
from footballcoach.ai.bc.pass_model import load_pass_model
VAR={"v2":(0,0),"flat":(1,0),"robust":(0,1),"flat_robust":(1,1)}
pm=load_pass_model("checkpoints/pass_model/pass_model_v2.pt")
R=[(f,t["seed"],r) for f in ("gen4","gen5") for t in json.load(open(f"{S}/{f}.json")) for r in t["rows"] if r["beyond"]<0 and "players" in r]
print(len(R),"stored states",flush=True); R=[R[i] for i in np.random.default_rng(0).permutation(len(R))[:N]]
N3=[(-.04,0,1),(0,0,1),(.04,0,1)]
NR=[(dy,dp,1+dw) for dy,dp,dw in ((0,0,0),(.1,0,0),(-.1,0,0),(0,.07,0),(0,-.07,0),(0,0,.08),(0,0,-.08),(.07,.05,.05),(-.07,-.05,-.05))]
D=[];t0=time.time()
with torch.no_grad():
  for i,(f,seed,row) in enumerate(R):
    sf,fr=PM.state_feats(row); sg=row["sign"]; A=row["players"]["attacker"];B=row["players"]["attacker_2"]; gx=sg*52.5
    own=float(torch.stack([torch.sigmoid(m(torch.tensor(sf)[None])) for m in pm.own_nets]).mean()); st=np.append(sf,1.).astype(np.float32)
    def sc(Y,PI,W,noise):
        k=np.concatenate([PM.kick_feats(fr,Y+dy,np.clip(PI+dp,0,None),W*dw,sg,1) for dy,dp,dw in noise])
        X=torch.tensor(np.concatenate([np.tile(st,(len(k),1)),k],1).astype(np.float32))
        E=torch.stack([torch.sigmoid(m(X)) for m in pm.kick_nets]).reshape(len(pm.kick_nets),len(noise),len(Y),-1).mean(1)
        mn=E.mean(0); g=mn[:,0]-E[:,:,0].std(0); return torch.where(mn[:,1]>=.5,g,g-1).numpy()
    rec=dict(seed=f"{f}{seed}",sf=sf.tolist(),own=own)
    for nm,(flat,rob) in VAR.items():
      for draw in (0,1):
        q=np.random.default_rng(i*2+draw); n=900
        ux,uy=gx-B["x"],-B["y"]; L=math.hypot(ux,uy) or 1; ux/=L;uy/=L
        ah,si=q.uniform(-3,18,n),q.uniform(-8,8,n); Y=np.arctan2(B["y"]+ah*uy+si*ux-A["y"],B["x"]+ah*ux-si*uy-A["x"])
        mx=math.radians(4) if flat else .7
        PI=np.radians(q.uniform(0,4,n)) if flat else np.radians(np.where(q.random(n)<.65,q.uniform(0,4,n),q.uniform(8,40,n)))
        W=q.uniform(.12,.85,n); noise=NR if rob else N3
        t=np.argsort(-sc(Y,PI,W,noise))[:30]; k=240
        Y=np.concatenate([Y[t],np.repeat(Y[t],8)+q.normal(0,.05,k)]);PI=np.concatenate([PI[t],np.clip(np.repeat(PI[t],8)+q.normal(0,.04,k),0,mx)]);W=np.concatenate([W[t],np.clip(np.repeat(W[t],8)*np.exp(q.normal(0,.12,k)),.1,.9)])
        b=int(sc(Y,PI,W,noise).argmax()); z=(Y[b:b+1],PI[b:b+1],W[b:b+1]); y=Y[b]+(0 if sg>0 else math.pi)
        K=[math.atan2(math.sin(y),math.cos(y)),float(PI[b]),float(W[b])]
        if draw: rec[nm]["k2"]=K; continue
        e=lambda *d: float(np.mean([sc(*z,[x])[0] for x in d]))
        rec[nm]=dict(k=K,g=float(sc(*z,N3)[0]),gr=float(sc(*z,NR)[0]),yaw5=e((.087,0,1),(-.087,0,1)),pit12=e((0,.21,1),(0,-.21,1)),pow10=e((0,0,1.1),(0,0,.9)))
    D.append(rec)
    if i%300==299: print(i+1,round(time.time()-t0),flush=True); json.dump(D,open(f"{S}/learn.json","w"))
json.dump(D,open(f"{S}/learn.json","w")); own=np.array([d["own"] for d in D])
for nm in VAR:
    a=lambda k:np.array([d[nm][k] for d in D]); lead=a("g")-own; w=lead>.1; K,K2=a("k"),a("k2"); P=np.degrees(K[:,1])
    dy=np.degrees(np.abs((K[:,0]-K2[:,0]+np.pi)%(2*np.pi)-np.pi)); dp=np.abs(P-np.degrees(K2[:,1]))
    print(f"{nm}: wanted {100*w.mean():.0f}% (judged under sloppy aim {100*((a('gr')-own)>.1).mean():.0f}%), mean lead over all states {np.where(w,lead,0).mean():.3f}; where wanted: own {own[w].mean():.2f} exact {a('g')[w].mean():.2f} sloppy {a('gr')[w].mean():.2f} yaw5 {a('yaw5')[w].mean():.2f} pitch12 {a('pit12')[w].mean():.2f} power10% {a('pow10')[w].mean():.2f}; pitch deciles {np.quantile(P[w],[.1,.25,.5,.75,.9]).round(1)}; redraw median/90%: yaw {np.median(dy[w]):.1f}/{np.quantile(dy[w],.9):.1f} pitch {np.median(dp[w]):.1f}/{np.quantile(dp[w],.9):.1f}")
