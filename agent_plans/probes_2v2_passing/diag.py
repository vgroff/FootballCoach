"""What does A do? One process. For each of A's decisions on the ball: teacher's choice (+ a second draw: label noise), the kick he makes."""
import sys,math,collections,numpy as np,torch
import handover as H, passval4
from footballcoach.ai.bc.pass_model import load_pass_model
from footballcoach.rules_ai import RulesAttackerAI
passval4.ARMS["hard"]=dict(passval4.ARMS["training"],tier_a="championship",tier_b="premier_league",tier_def="premier_league")
ck,arm,N=sys.argv[1],sys.argv[2],int(sys.argv[3]); H.CK=ck; pm=load_pass_model("checkpoints/pass_model/pass_model_v2.pt"); ru=RulesAttackerAI()
wrap=lambda a:(a+math.pi)%(2*math.pi)-math.pi
rec=[];noise=[];end=collections.Counter()
for s in range(60000,60000+N):
    d,lp,m,tr=H.setup(arm,s); A=m.player_by_id("attacker");B=m.player_by_id("attacker_2"); torch.manual_seed(s); n=0; kc=A.kick_count
    P={"carrier":A,"mate":B,"defender":m.player_by_id("defender"),"keeper":m.player_by_id("keeper")}; pend=None; last=None
    while True:
        want=None; on=m.ball.possessed_by=="attacker"; bey=ru._beyond_line(B,m)
        if n%6==0 and on:
            if bey<0:
                f=lambda q:pm.choose(P,1,bey,m.time_s,m.pitch.half_length,m.pitch.half_width,np.random.default_rng(q),margin=.1,min_receive_prob=.5)
                want=f(n)
                if want and len(noise)<400:
                    w2=f(n+999)
                    if w2: noise.append((abs(math.degrees(wrap(want["yaw"]-w2["yaw"]))),abs(want["pitch"]-w2["pitch"])*57.3,abs(want["power"]-w2["power"])))
            last=dict(want=want,bey=bey,bd=math.hypot(B.position.x-A.position.x,B.position.y-A.position.y),by=math.atan2(B.position.y-A.position.y,B.position.x-A.position.x),gd=52.5-A.position.x,t=n*.04); rec.append(dict(last,kick=None)) 
        e=lp.step(); n+=1
        if A.kick_count>kc and last is not None:
            kc=A.kick_count; v=m.ball.velocity; rec[-1]["kick"]=(math.atan2(v.y,v.x),math.degrees(math.atan2(v.z,math.hypot(v.x,v.y))),v.length()); rec[-1]["ep"]=s
            rec[-1]["seq"]=0; 
            # who gets it next
            fol=None; 
            rec[-1]["_open"]=True
        if rec and rec[-1].get("_open") and m.ball.possessed_by: rec[-1]["next"]=m.ball.possessed_by; rec[-1]["_open"]=False
        if e: end[lp.last_outcome]+=1; break
print(ck,arm,dict(end),"decisions on ball per match",round(len(rec)/N,1))
nz=np.array(noise); print("label noise between two teacher draws: median yaw/pitch deg, power",np.median(nz,0).round(2),"90%",np.quantile(nz,.9,0).round(2))
for lab,f in (("teacher wants pass",lambda r:r["want"]),("no pass wanted, B onside",lambda r:not r["want"] and r["bey"]<0),("B offside",lambda r:r["bey"]>=0)):
    r=[x for x in rec if f(x)]; k=[x for x in r if x["kick"]]
    if not k: print(lab,len(r),"no kicks"); continue
    big=[x for x in k if x["kick"][2]>8]
    print(f"{lab}: {len(r)} decisions, kicks {len(k)} ({100*len(k)/len(r):.0f}%), fast (>8 m/s) {len(big)}; speed quartiles {np.quantile([x['kick'][2] for x in k],[.25,.5,.75]).round(1)}; next ball: {dict(collections.Counter(x.get('next','nobody/out/goal') for x in k))}; towards B within 20 deg {100*np.mean([abs(math.degrees(wrap(x['kick'][0]-x['by'])))<20 for x in k]):.0f}%")
    if r[0]["want"] is not None or lab.startswith("teacher"):
        print("    vs label: yaw err median",round(np.median([abs(math.degrees(wrap(x['kick'][0]-x['want']['yaw']))) for x in k]),1),"pitch err",round(np.median([abs(x['kick'][1]-math.degrees(x['want']['pitch'])) for x in k]),1),"label speed ~",round(np.median([x['want']['power'] for x in k]),2),"label pitch",np.quantile([math.degrees(x['want']['pitch']) for x in r],[.25,.5,.75]).round(1))
