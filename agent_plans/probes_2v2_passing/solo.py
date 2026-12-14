"""1v2 and 2v2 whole matches: outcome by what A's FIRST kick was. usage: solo.py CKPT KEY N"""
import sys,math,collections,numpy as np,torch
torch.set_num_threads(1)
import handover as H
from footballcoach.ui import scenarios as S
ck,key,N=sys.argv[1],sys.argv[2],int(sys.argv[3]); C=collections.defaultdict(collections.Counter); sp=[];pit=[];off=[]
T=dict(tier_a="championship",tier_def="premier_league",tier_gk="patsy")
if "2v2" in key: T.update(tier_b="premier_league",b_onside_depth_min_m=.5,b_onside_depth_max_m=3.,b_onside_prob=.8)
d=next(x for x in S.SCENARIOS if x.key==key)
import inspect
for s in range(62000,62000+N):
    kw=dict(checkpoint=ck,attacker_a="network",attacker_b="network",defender_ctrl="network",keeper_ctrl="network",random_trial=True,seed=s,**T)
    if "2v2" not in key: kw={("attacker" if k=="attacker_a" else k):v for k,v in kw.items() if k!="attacker_b"}
    lp=S.ScenarioLoop(definition=d,kwargs=kw,timeout_ticks=375,max_trials=1,linger_s=0.0); m=lp.match; m.dt_s=.04
    for p in m.players: p.ai.decision_interval_ticks=6; p.ai._ticks_since_decision=6
    A=m.player_by_id("attacker"); torch.manual_seed(s); kc=A.kick_count; cat="no kick"; n=0
    while True:
        e=lp.step(); n+=1
        if cat=="no kick" and A.kick_count>kc:
            v=m.ball.velocity; a=math.atan2(v.y,v.x); gx=math.copysign(52.5,math.cos(a)); y=A.position.y+math.tan(a)*(gx-A.position.x); dist=math.hypot(52.5-abs(A.position.x),A.position.y)
            cat="kick at goal" if abs(y)<5 else "kick elsewhere"
            if abs(y)<5: sp.append(v.length()); pit.append(math.degrees(math.atan2(v.z,math.hypot(v.x,v.y)))); off.append(dist)
        if e: break
    C[cat][lp.last_outcome]+=1
g=sum(c["goal"] for c in C.values()); print(f"{ck[-30:]} {key}: {N} matches, goals {100*g/N:.0f}%; at-goal kicks: speed {np.median(sp):.1f} pitch {np.median(pit):.1f} distance {np.median(off):.1f}")
for k,c in C.items(): print("    first kick:",k,sum(c.values()),dict(c),flush=True)
