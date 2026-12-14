"""Counterfactual value of a pass: fork the all-network 2v2 at moments when A has the ball.
usage: passval.py TRIALS PROCS OUT.json"""
import collections, copy, dataclasses, json, math, multiprocessing as mp, sys, time, traceback
CK="phase2_run87/checkpoint211.pt"
ARMS={"training":dict(tier_a="boosted",tier_b="boosted",tier_def="patsy",tier_gk="patsy",b_onside_depth_min_m=0.5,b_onside_depth_max_m=3.0,b_onside_prob=0.8),
      "viewer":dict(tier_a="championship",tier_b="premier_league",tier_def="premier_league",tier_gk="patsy")}
S1,S2,SR=6,24,12
def trial(a):
    arm,seed=a
    try:
        import torch; torch.set_num_threads(1)
        from footballcoach.ui import scenarios as S
        from footballcoach.ai.eval.hybrid_players import RulesUntilPossessionAI
        from footballcoach.rules_ai import NeuralPlayerAI, RulesAttackerAI, StopWhenIdleAI, retime_rules_ais
        from footballcoach.ai.ppo.batched_rollout_worker import _stack_obs_dicts
        from footballcoach.orders import PassOrder, plan_through_balls
        d=next(x for x in S.SCENARIOS if x.key=="phase2_2v2_viewer")
        kw=dict(checkpoint=CK,attacker_a="network",attacker_b="network",defender_ctrl="network",keeper_ctrl="network",random_trial=True,seed=seed,**ARMS[arm])
        lp=S.ScenarioLoop(definition=d,kwargs=kw,timeout_ticks=375,max_trials=1,linger_s=0.0)
        m=lp.match; m.dt_s=0.04
        for p in m.players:
            assert type(p.ai).__name__=="NeuralPlayerAI",type(p.ai)
            p.ai.decision_interval_ticks=6; p.ai._ticks_since_decision=6
        tr=m.players[0].ai.sample_action_fn.__self__
        rules=RulesAttackerAI(); cfg=rules.cfg
        def forks(specs,tseed):
            """Play all (order, seed, brules) copies of the current match in lockstep, one batched network call per decision."""
            torch.manual_seed(tseed); L=[]
            for order,s,brules in specs:
                c=copy.deepcopy(lp,memo={id(tr):tr,id(d):d}); mm=c.match; mm.rng.seed(s)
                A=mm.player_by_id("attacker"); B=mm.player_by_id("attacker_2")
                if brules:
                    o=B.ai; B.ai=RulesUntilPossessionAI(o.sample_action_fn,decision_interval_ticks=6,max_episode_s=o.max_episode_s,task_phase=o.task_phase)
                    B.ai._episode_ticks=o._episode_ticks; B.current_order=None; retime_rules_ais(mm)
                net=A.ai
                if order is not None: A.ai=StopWhenIdleAI(); A.current_order=dataclasses.replace(order)
                L.append(dict(c=c,m=mm,A=A,net=net,order=order,played=order is None,first=None,rec=False,val=None,n=0,res=None,done=False))
            while True:
                live=[f for f in L if not f["done"]]
                if not live: break
                obs=[]; ais=[]
                for f in live:
                    due=[p for p in f["m"].players if isinstance(p.ai,NeuralPlayerAI) and p.ai.is_due_for_decision()]
                    f["skip"]=bool(due)
                    if due: f["m"].advance_state_timers()
                    for p in due: obs.append(p.ai.prepare(p,f["m"],0)); ais.append(p.ai)
                if obs:
                    for ai,r in zip(ais,tr._sample_action_batch(_stack_obs_dicts(obs))): ai._precomputed_result=r
                for f in live:
                    mm=f["m"]; end=f["c"].step(skip_state_timers=f["skip"]); f["n"]+=1; h=mm.ball.possessed_by
                    if not f["played"] and h!="attacker":
                        f["played"]=True; f["A"].ai=f["net"]; f["A"].current_order=None; f["net"]._ticks_since_decision=6; f["net"].last_transition=None
                    elif f["order"] is not None and f["played"] and f["val"] is None and f["net"].last_transition is not None: f["val"]=float(f["net"].last_transition["value"])
                    if h and f["first"] is None and h!="attacker": f["first"]=h
                    if h=="attacker_2": f["rec"]=True
                    if end: f["done"]=True; f["res"]=(f["c"].last_outcome,f["first"],f["rec"],mm.ball.last_touched_by_player_id,f["val"],f["n"])
                    elif f["n"]>15 and not f["played"]: f["done"]=True
            return [f["res"] for f in L]
        rows=[]; n=0; nextok=6
        while True:
            # decision boundary, A in control
            if n>=nextok and n%6==0 and m.ball.possessed_by=="attacker" and len(rows)<6:
                nextok=n+18
                A=m.player_by_id("attacker"); B=m.player_by_id("attacker_2"); D=m.player_by_id("defender"); G=m.player_by_id("keeper")
                sg=rules._sign(A); beyond=rules._beyond_line(B,m); gx=sg*m.pitch.half_length
                gd=lambda p: math.hypot(gx-p.position.x,p.position.y)
                tv=A.ai.last_transition.get("value") if A.ai.last_transition else None
                row=dict(arm=arm,seed=seed,t=round(n*.04,2),beyond=beyond,a_goal=gd(A),b_goal=gd(B),
                    a_def=A.position.distance_to(D.position),b_def=B.position.distance_to(D.position),d_goal=gd(D),
                    pos={p.player_id:[round(sg*p.position.x,1),round(sg*p.position.y,1)] for p in m.players},
                    v=float(tv) if tv is not None else None)
                base=seed*1000+n
                if beyond<0:
                    cands=[("feet",PassOrder(target_position=B.position,target_player_id="attacker_2"),None)]
                    tbs=[dataclasses.replace(rules.through_ball,arrival_speed_mps=float(ar),lead_scale=float(l),max_lead_s=min(float(c),rules.through_ball.max_lead_s),break_extra_angles_deg=tuple(cfg["break_extra_angles_deg"]))
                        for ar in {rules.through_ball.arrival_speed_mps,*cfg["extra_arrival_speeds_mps"]} for l in {rules.through_ball.lead_scale,*cfg["extra_lead_scales"]} for c in cfg["max_lead_candidates_s"]]
                    pl=[]
                    for brk in (False,True):
                        for tb,p in zip(tbs,plan_through_balls(A,B,m,tbs,brk)):
                            if p is None or abs(p.aim_point.x)>m.pitch.half_length-2: continue
                            pl.append((rules._pass_unsafe_reason(A,p,m) is None,rules._chance(p.aim_point,A,m),tb,p,brk))
                    pl.sort(key=lambda z:(z[0],z[1]),reverse=True); kept=[]
                    for z in pl:
                        if all(z[3].aim_point.distance_to(k[3].aim_point)>2.5 for k in kept): kept.append(z)
                        if len(kept)==4: break
                    row["n_safe"]=sum(z[0] for z in pl)
                    for z in kept: cands.append(("through" if z[0] else "through_unsafe",PassOrder(target_position=B.position,target_player_id="attacker_2",through_ball=z[2],receiver_breaks=z[4]),z[3].aim_point))
                    import random as _r; from footballcoach.mathutils.vector3 import Vector3
                    q=_r.Random(base)
                    while len(cands)<10:   # trial and error: random point ahead of / beside B, random pace
                        ahead,side=q.uniform(0,15),q.uniform(-6,6)
                        ux,uy=gx-B.position.x,-B.position.y; L=math.hypot(ux,uy) or 1; ux/=L; uy/=L
                        x=B.position.x+ahead*ux-side*uy; y=B.position.y+ahead*uy+side*ux
                        if abs(x)>m.pitch.half_length-2 or abs(y)>m.pitch.half_width-2: continue
                        cands.append(("random",PassOrder(target_position=Vector3(x,y,0.0),power_multiplier=q.uniform(0.7,1.4)),Vector3(x,y,0.0)))
                    R=forks([(o,base*100+k*S1+i,False) for k,(_,o,_a) in enumerate(cands) for i in range(S1)]+[(None,base*100+80+i,False) for i in range(10)],base)
                    s1=[R[k*S1:(k+1)*S1] for k in range(10)]; own1=R[10*S1:]
                    g=[sum(x is not None and x[0]=="goal" for x in r)/S1 for r in s1]; b=max(range(10),key=lambda i:g[i]); o=cands[b][1]
                    R=forks([(None,base*100+200+i,False) for i in range(S2)]+[(o,base*100+300+i,False) for i in range(S2)]+[(o,base*100+400+i,True) for i in range(SR)],base+1)
                    desc=lambda z: dict(kind=z[0],aim=None if z[2] is None else [round(z[2].x,2),round(z[2].y,2)],mult=z[1].power_multiplier,brk=z[1].receiver_breaks,
                        tb=None if z[1].through_ball is None else [z[1].through_ball.arrival_speed_mps,z[1].through_ball.lead_scale,z[1].through_ball.max_lead_s])
                    row.update(kind=cands[b][0],cands=[desc(z) for z in cands],best=b,s1=s1,own1=own1,own=R[:S2],pas=R[S2:2*S2],pas_r=R[2*S2:],tick=n)
                else: row["own"]=forks([(None,base*100+200+i,False) for i in range(6)],base)
                rows.append(row)
            torch.manual_seed(seed*7+n)
            end=lp.step(); n+=1
            if end: break
        return dict(arm=arm,seed=seed,outcome=lp.last_outcome,last=m.ball.last_touched_by_player_id,rows=rows)
    except Exception: return traceback.format_exc()
if __name__=="__main__":
    N,P=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); res=[]
    jobs=[(a,71000+i) for i in range(N) for a in ARMS]
    with mp.get_context("spawn").Pool(P) as p:
        for r in p.imap_unordered(trial,jobs):
            if isinstance(r,str): print(r,flush=True); continue
            res.append(r)
            if len(res)%40==0: print(len(res),round(time.time()-t0),flush=True); json.dump(res,open(sys.argv[3],"w"))
    json.dump(res,open(sys.argv[3],"w")); print("done",len(res),round(time.time()-t0))
