"""Whose fault is a failed pass? A's kick (net|teacher) x B's run (net|rules|rules_after = rules only once the pass is struck).
usage: cross.py CKPT ARM N A_MODE B_MODE. Counts the first kick per match made in a 'teacher wants a pass' decision."""
import sys,math,collections,numpy as np,torch
torch.set_num_threads(1)
import handover as H, passval4
from passval4 import RawKick
from footballcoach.ai.bc.pass_model import load_pass_model
from footballcoach.ai.eval.hybrid_players import RulesUntilPossessionAI
from footballcoach.rules_ai import RulesAttackerAI,StopWhenIdleAI,retime_rules_ais
passval4.ARMS["hard"]=dict(passval4.ARMS["training"],tier_a="championship",tier_b="premier_league",tier_def="premier_league")
ck,arm,N,AM,BM=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5]; H.CK=ck
pm=load_pass_model("checkpoints/pass_model/pass_model_v2.pt"); ru=RulesAttackerAI(); nx=collections.Counter(); goal=[];allg=[];skip=0
def rules_b(m,B):
    o=B.ai; B.ai=RulesUntilPossessionAI(o.sample_action_fn,decision_interval_ticks=6,max_episode_s=o.max_episode_s,task_phase=o.task_phase)
    B.ai._episode_ticks=getattr(o,"_episode_ticks",0); B.current_order=None; retime_rules_ais(m)
for s in range(61000,61000+N):
    d,lp,m,tr=H.setup(arm,s); A=m.player_by_id("attacker");B=m.player_by_id("attacker_2"); torch.manual_seed(s); n=0; kc=A.kick_count
    P={"carrier":A,"mate":B,"defender":m.player_by_id("defender"),"keeper":m.player_by_id("keeper")}; want=None; st=0; nxt=None; net=A.ai
    if BM=="rules": rules_b(m,B)
    if BM=="rules_until":
        o=B.ai; B.ai=RulesUntilPossessionAI(o.sample_action_fn,decision_interval_ticks=6,max_episode_s=o.max_episode_s,task_phase=o.task_phase,switch_on="teammate_kick"); B.current_order=None; retime_rules_ais(m)
    if BM=="net_go":
        def go(g):
            if st==1 and m.ball.possessed_by is None: g.exec_move=True; g.sprint=True
        B.ai.gating_override=go
    while True:
        if st==0 and n%6==0:
            want=None
            if m.ball.possessed_by=="attacker":
                bey=ru._beyond_line(B,m)
                if bey<0: want=pm.choose(P,1,bey,m.time_s,m.pitch.half_length,m.pitch.half_width,np.random.default_rng(n),margin=.1,min_receive_prob=.5,max_pitch_deg=4.0)
            if want and AM=="teacher": A.ai=StopWhenIdleAI(); A.current_order=RawKick(want["yaw"],want["pitch"],want["power"])
        e=lp.step(); n+=1
        if A.kick_count>kc:
            kc=A.kick_count
            if st==0 and want:
                st=1
                if AM=="teacher": A.ai=net; A.current_order=None; net._ticks_since_decision=6
                if BM=="rules_after": rules_b(m,B)
        h=m.ball.possessed_by
        if st==1 and nxt is None and h and h!="attacker": nxt=h
        if e: break
    g=lp.last_outcome=="goal"; allg.append(g)
    if st==1: nx[nxt or "nobody/out/goal"]+=1; goal.append(g)
k=len(goal); print(f"{ck[-22:]} {arm} A={AM} B={BM}: {N} matches, goals {100*np.mean(allg):.0f}%; passes {k}: B first {100*nx['attacker_2']/max(k,1):.0f}%, then goal {100*np.mean(goal) if k else 0:.0f}%  {dict(nx)}",flush=True)
