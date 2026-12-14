"""Can a perfect copy of the rules run receive, at the network's cadence? B plays the rules LABEL (move / sprint / direction), held for a decision.
usage: ceiling.py CKPT ARM N MODE...   MODE: net | label | label_from_kick | dir (network's gates, label's direction) | gates (network's direction, label's gates) | noiseX (label + X deg sampling noise) | biasX (label turned X deg all match, random side)"""
import sys,math,random,collections,numpy as np,torch
torch.set_num_threads(1)
import handover as H, passval4
from passval4 import RawKick
from footballcoach.ai.bc.pass_model import load_pass_model
from footballcoach.ai.bc.role_experts import RulesExpert
from footballcoach.rules_ai import RulesAttackerAI,StopWhenIdleAI
from footballcoach.ui.scenarios import _IdleFallbackAI
passval4.ARMS["hard"]=dict(passval4.ARMS["training"],tier_a="championship",tier_b="premier_league",tier_def="premier_league")
ck,arm,N=sys.argv[1],sys.argv[2],int(sys.argv[3]); H.CK=ck; pm=load_pass_model("checkpoints/pass_model/pass_model_v2.pt"); ru=RulesAttackerAI()
for mode in sys.argv[4:]:
    nokick=mode.endswith("_nokick"); full=mode; mode=mode.replace("_nokick",""); touch=0; arm_n=0; nx=collections.Counter(); goals=[]; allg=[]
    for s in range(61000,61000+N):
        d,lp,m,tr=H.setup(arm,s); A=m.player_by_id("attacker");B=m.player_by_id("attacker_2"); torch.manual_seed(s); n=0; kc=A.kick_count; net=A.ai; st=0; want=None; nxt=None; rq=random.Random(s); side=rq.choice((-1,1))
        P={"carrier":A,"mate":B,"defender":m.player_by_id("defender"),"keeper":m.player_by_id("keeper")}; box={}
        if mode!="net":
            ex=RulesExpert(_IdleFallbackAI(RulesAttackerAI()),None,B)
            ex.hold_ticks=6 if mode.startswith("held") else 0
            if mode=="tick": B.ai.decision_interval_ticks=1
            def lab(p,mm): box["l"]=ex.label(p,mm); return box["l"]
            def ov(g):
                l=box.get("l")
                if l is None or not l.valid or m.ball.possessed_by=="attacker_2" or B.kick_count>0: return
                if mode=="label_from_kick" and st==0: return
                if mode!="dir": g.exec_move=l.exec_move>.5; g.sprint=l.sprint>.5
                if mode=="gates" or l.move_direction is None or abs(l.move_direction[0])+abs(l.move_direction[1])<1e-6: return
                a=math.atan2(l.move_direction[1],l.move_direction[0])
                if mode.startswith("heldnoise"): a+=math.radians(rq.gauss(0,float(mode[9:])))
                if mode.startswith("noise"): a+=math.radians(rq.gauss(0,float(mode[5:])))
                if mode.startswith("bias"): a+=side*math.radians(float(mode[4:]))
                g.move_direction=np.array([math.cos(a),math.sin(a)],np.float32)
            B.ai.bc_label_fn=lab; B.ai.gating_override=ov
        prev=B.ai.gating_override
        def ov2(g,prev=prev,B=B,m=m):
            if prev is not None: prev(g)
            if nokick and m.ball.possessed_by!="attacker_2": g.kick_this_tick=False
        B.ai.gating_override=ov2; tc=False; bk=0
        while True:
            if st==0 and n%6==0:
                want=None
                if m.ball.possessed_by=="attacker":
                    bey=ru._beyond_line(B,m)
                    if bey<0: want=pm.choose(P,1,bey,m.time_s,m.pitch.half_length,m.pitch.half_width,np.random.default_rng(n),margin=.1,min_receive_prob=.5,max_pitch_deg=4.0)
                if want: A.ai=StopWhenIdleAI(); A.current_order=RawKick(want["yaw"],want["pitch"],want["power"])
            e=lp.step(); n+=1
            if A.kick_count>kc:
                kc=A.kick_count
                if st==0 and want: st=1; A.ai=net; A.current_order=None; net._ticks_since_decision=6
            h=m.ball.possessed_by
            if st==1 and nxt is None and not tc and (h=="attacker_2" or m.ball.last_touched_by_player_id=="attacker_2"): tc=True; touch+=1; arm_n+= h!="attacker_2"
            if mode=="tick" and h=="attacker_2": B.ai.decision_interval_ticks=6
            if st==1 and nxt is None and h and h!="attacker": nxt=h
            if e: break
        g=lp.last_outcome=="goal"; allg.append(g)
        if st==1: nx[nxt or "nobody"]+=1; goals.append(g)
    k=max(1,len(goals)); print(f"{ck[-20:]} {arm} B={full}: passes {len(goals)}/{N}, B first {100*nx['attacker_2']/k:.0f}%, then goal {100*np.mean(goals):.0f}%, all {100*np.mean(allg):.0f}%, B touched first {100*touch/k:.0f}% (kicked it on at once {arm_n})",dict(nx),flush=True)
