"""Small model: P(goal), P(B receives) for a kick (yaw,pitch,power) from a state; and P(goal) of A's own play."""
import json,sys,numpy as np,torch,torch.nn as nn
IDS=["attacker","attacker_2","defender","keeper"]
ATK=None
def state_feats(r,mir=1):
    sg=r["sign"]; P=r["players"]; a=P["attacker"]; f=[]; out={}
    for i in IDS:
        p=P[i]; out[i]=(sg*p["x"],mir*sg*p["y"],sg*p["vx"],mir*sg*p["vy"])
    ax,ay,avx,avy=out["attacker"]; gx=52.5
    for i in IDS:
        x,y,vx,vy=out[i]; h=P[i]["h"]+(0 if sg>0 else np.pi); hx,hy=np.cos(h),mir*np.sin(h)
        f+=[(x-ax)/20,(y-ay)/20,vx/8,vy/8,hx,hy,(gx-x)/30,y/20,np.hypot(x-ax,y-ay)/20,np.hypot(gx-x,y)/30,P[i]["st"]]+[P[i]["at"][k] for k in sorted(P[i]["at"])]
    f+=[r["beyond"]/10,r["t"]/10]
    return np.array(f,np.float32),out
def kick_feats(out,Y,PI,W,sg,mir,speedmax=32.):
    """Y world yaw; vectorised over kicks."""
    yaw=Y+(0 if sg>0 else np.pi); c,s=np.cos(yaw),mir*np.sin(yaw); ax,ay,avx,avy=out["attacker"]
    sp=W*speedmax*np.cos(PI); f=[c,s,PI,W,np.sin(PI)*W*speedmax/10,sp/20,(2*W*speedmax*np.sin(PI)/9.81),sp*(2*W*speedmax*np.sin(PI)/9.81)/20,avx*c/8+avy*s/8]
    gx=52.5-ax; f+=[ (np.where(c>.05,ay+s/np.maximum(c,.05)*gx,99*np.sign(s))/20).clip(-3,3)]
    for i in IDS[1:]:
        x,y,vx,vy=out[i]; dx,dy=x-ax,y-ay; al=dx*c+dy*s; pe=-dx*s+dy*c; va=vx*c+vy*s; vp=-vx*s+vy*c
        t=np.clip(al/np.maximum(sp,2),0,3); f+=[al/20,pe/10,va/8,vp/8,t,np.abs(pe)/10,(pe+vp*t)/10,np.abs(pe+vp*t)/10,np.arctan2(pe,al)]
    return np.stack([np.broadcast_to(np.asarray(z,np.float32),np.shape(Y)) for z in f],1).astype(np.float32)
class Net(nn.Module):
    def __init__(s,n,o,h=192,p=.15):
        super().__init__(); s.register_buffer("mu",torch.zeros(n)); s.register_buffer("sd",torch.ones(n)); s.n=nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,o))
    def forward(s,x): return s.n((x-s.mu)/s.sd)
_Z=None
def load_models():
    global _Z
    if _Z is None:
        import os; d=torch.load(os.environ["PM"],map_location="cpu"); mk=lambda sd,n,o,h: (lambda t:(t.load_state_dict(sd),t.eval())[1])(Net(n,o,h))
        _Z=([mk(x,d["nk"],2,256) for x in d["K"]],[mk(x,d["no"],1,64) for x in d["O"]])
    return _Z
def load(path,seeds):
    XK=[];YK=[];NK=[];XO=[];YO=[];NO=[];KS=[];sid=0
    for t in json.load(open(path)):
        if not seeds(t["seed"]): continue
        for r in t["rows"]:
            if "C" not in r: continue
            mode=1. if t["mode"]=="rules" else 0.; w=[(c,h) for c,h in zip(r["C"],r["H"]) if c[0]=="raw" and h]
            Y,PI,W=np.array([c[1:] for c,_ in w]).T; g=np.array([[sum(x is not None and x[0]=="goal" for x in h),sum(bool(x and x[1]) for x in h)] for _,h in w],np.float32); n=np.array([len(h) for _,h in w],np.float32)
            own=r["own1"]+r["own"]
            for mir in (1,-1):
                sf,out=state_feats(r,mir); k=kick_feats(out,Y,PI,W,r["sign"],mir)
                XK.append(np.concatenate([np.tile(np.append(sf,mode),(len(w),1)),k],1)); YK.append(g/n[:,None]); NK.append(n); KS.append(np.full(len(w),sid))
                XO.append(sf); YO.append(sum(x[0]=="goal" for x in own if x)/len(own)); NO.append(len(own))
            sid+=1
    f=lambda l:torch.tensor(np.concatenate(l).astype(np.float32))
    return f(XK),f(YK),f(NK),torch.tensor(np.stack(XO).astype(np.float32)),torch.tensor(np.array(YO,np.float32))[:,None],torch.tensor(np.array(NO,np.float32)),np.concatenate(KS)
def fit(X,Y,N,Xv,Yv,Nv,ep,bs,wd,h,p,seed,lr=1e-3):
    torch.manual_seed(seed); d="cuda"; net=Net(X.shape[1],Y.shape[1],h,p).to(d); net.mu.copy_(X.mean(0)); net.sd.copy_(X.std(0)+1e-3)
    X,Y,N,Xv,Yv,Nv=[z.to(d) for z in (X,Y,N,Xv,Yv,Nv)]; opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=wd); best=(9,None,0); bce=nn.functional.binary_cross_entropy_with_logits
    for e in range(ep):
        net.train(); 
        for i in torch.randperm(len(X),device=d).split(bs):
            l=(bce(net(X[i]),Y[i],reduction="none").mean(1)*N[i]).sum()/N[i].sum(); opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v=float((bce(net(Xv),Yv,reduction="none")[:,0]*Nv).sum()/Nv.sum())
        if v<best[0]: best=(v,{k:z.cpu().clone() for k,z in net.state_dict().items()},e)
    net.load_state_dict(best[1]); return net.cpu().eval(),best[0],best[2]
if __name__=="__main__":
    paths=sys.argv[1].split(","); out=sys.argv[2]; import collections
    sets=[]
    for f in (lambda s:s%6<4,lambda s:s%6==4,lambda s:s%6==5):
        z=[load(p,f) for p in paths]; sets.append([torch.cat([q[i] for q in z]) for i in range(6)]+[np.concatenate([q[6]+1e6*j for j,q in enumerate(z)])])
    tr,va,te=sets; print("kicks",len(tr[0]),"states",len(tr[3])//2,"test states",len(te[3])//2)
    K=[fit(*tr[:3],*va[:3],30,4096,1e-2,256,.2,s) for s in range(4)]; O=[fit(*tr[3:6],*va[3:6],150,256,1e-1,64,.3,s) for s in range(4)]
    print("val epochs",[k[2] for k in K],[o[2] for o in O])
    pr=lambda M,X:torch.stack([torch.sigmoid(m[0](X)) for m in M]).mean(0)
    with torch.no_grad(): pk=pr(K,te[0]); po=pr(O,te[3])
    b=lambda p,y,n:float((nn.functional.binary_cross_entropy(p,y,reduction="none")*n).sum()/n.sum())
    for nm,p,y,n,base in (("goal|pass",pk[:,0],te[1][:,0],te[2],(tr[1][:,0]*tr[2]).sum()/tr[2].sum()),("received",pk[:,1],te[1][:,1],te[2],(tr[1][:,1]*tr[2]).sum()/tr[2].sum()),("goal|own",po[:,0],te[4][:,0],te[5],(tr[4][:,0]*tr[5]).sum()/tr[5].sum())):
        print(f"  TEST {nm}: logloss model {b(p,y,n):.3f} constant {b(torch.full_like(p,float(base)),y,n):.3f}; corr {np.corrcoef(p,y)[0,1]:.2f}; calibration",[(round(float(p[i].mean()),2),round(float((y[i]*n[i]).sum()/n[i].sum()),2)) for i in torch.tensor_split(torch.argsort(p),5)])
    torch.save(dict(K=[k[0].state_dict() for k in K],O=[o[0].state_dict() for o in O],nk=tr[0].shape[1],no=tr[3].shape[1]),out)
