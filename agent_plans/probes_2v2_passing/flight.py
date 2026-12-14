"""After the teacher's pass: network B's direction vs the rules run, per decision since the kick. usage: flight.py CKPT ARM N"""
import sys,math,collections,numpy as np,torch
torch.set_num_threads(1)
import handover as H, passval4
from passval4 import RawKick
from footballcoach.ai.bc.pass_model import load_pass_model
from footballcoach.ai.bc.role_experts import RulesExpert
from footballcoach.rules_ai import RulesAttackerAI,StopWhenIdleAI
from footballcoach.ui.scenarios import _IdleFallbackAI
passval4.ARMS["hard"]=dict(passval4.ARMS["training"],tier_a="championship",tier_b="premier_league",tier_def="premier_league")
ck,arm,N=sys.argv[1],sys.argv[2],int(sys.argv[3]); H.CK=ck; pm=load_pass_model("checkpoints/pass_model/pass_model_v2.pt"); ru=RulesAttackerAI()
D=collections.defaultdict(list); res=collections.Counter(); w=lambda a:abs(math.degrees((a+math.pi)%(2*math.pi)-math.pi)); first={True:[],False:[]}
for s in range(61000,61000+N):
    d,lp,m,tr=H.setup(arm,s); A=m.player_by_id("attacker");B=m.player_by_id("attacker_2"); torch.manual_seed(s); n=0; kc=A.kick_count; net=A.ai; st=0; k=0; want=None; nxt=None; errs=[]
    P={"carrier":A,"mate":B,"defender":m.player_by_id("defender"),"keeper":m.player_by_id("keeper")}; ex=RulesExpert(_IdleFallbackAI(RulesAttackerAI()),None,B)
    box={}
    B.ai.bc_label_fn=lambda p,mm: box.__setitem__("l",ex.label(p,mm)) or box["l"]
    while True:
        if st==0 and n%6==0:
            want=None
            if m.ball.possessed_by=="attacker":
                bey=ru._beyond_line(B,m)
                if bey<0: want=pm.choose(P,1,bey,m.time_s,m.pitch.half_length,m.pitch.half_width,np.random.default_rng(n),margin=.1,min_receive_prob=.5,max_pitch_deg=4.0)
            if want: A.ai=StopWhenIdleAI(); A.current_order=RawKick(want["yaw"],want["pitch"],want["power"])
        box.clear(); loose=m.ball.possessed_by is None
        e=lp.step(); n+=1
        if st==1 and nxt is None and loose and "l" in box:
            l=box["l"]; g=B.ai._last_gating; k+=1
            if l.valid and l.exec_move>.5 and g.move_direction is not None:
                md=l.move_direction if hasattr(l,"move_direction") else None
                q=w(math.atan2(g.move_direction[1],g.move_direction[0])-math.atan2(md[1],md[0])); D[min(k,6)].append((q,g.exec_move,g.sprint,l.sprint)); errs.append(q)
        if A.kick_count>kc:
            kc=A.kick_count
            if st==0 and want: st=1; A.ai=net; A.current_order=None; net._ticks_since_decision=6; off=m.offside_state.is_restricted("attacker_2"); res["B restricted at the kick" if off else "B onside at the kick"]+=1
        h=m.ball.possessed_by
        if st==1 and nxt is None and h and h!="attacker": nxt=h; res["first: "+h]+=1; first[h=="attacker_2"].append(np.median(errs) if errs else np.nan)
        if e: break
print(ck,arm,dict(res))
for k in sorted(D):
    x=np.array(D[k],float); print(f"  decision {k}{'+' if k==6 else ''} after the kick: n={len(x)} direction error median {np.median(x[:,0]):.0f} deg, 75% {np.quantile(x[:,0],.75):.0f}, over 30 deg {100*np.mean(x[:,0]>30):.0f}%; moves {100*x[:,1].mean():.0f}% sprints {100*x[:,2].mean():.0f}% (rules sprints {100*x[:,3].mean():.0f}%)")
print("  per pass, median error: received",np.nanmedian(first[True]).round(0),"lost",np.nanmedian(first[False]).round(0))
