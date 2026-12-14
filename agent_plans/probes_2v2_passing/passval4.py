"""Strong pass search: at EVERY decision with A on the ball and B onside, ~66 kicks (yaw, pitch, power in the network's own
kick terms, plus planner passes) with successive halving + mutation; winner vs own play on fresh seeds.
usage: pass_search2.py MATCHES PROCS OUT.json arm:mode [arm:mode ...]   (mode net|rules = who makes B's runs in pass playouts)"""
import collections, copy, dataclasses, json, math, multiprocessing as mp, sys, time, traceback
CK="phase2_run87/checkpoint211.pt"
ARMS={"training":dict(tier_a="boosted",tier_b="boosted",tier_def="patsy",tier_gk="patsy",b_onside_depth_min_m=0.5,b_onside_depth_max_m=3.0,b_onside_prob=0.8),
      "viewer":dict(tier_a="championship",tier_b="premier_league",tier_def="premier_league",tier_gk="patsy")}
FRESH=32
@dataclasses.dataclass
class RawKick:
    yaw: float; pitch: float; power: float
    status: object=None; on_complete: object=None
    def execute(self,player,match,dt):
        from footballcoach.engine.kick_intent import KickIntent
        from footballcoach.mathutils.vector3 import Vector3
        c=math.cos(self.pitch)
        player.pending_kick=KickIntent("direction",self.power,direction_3d=Vector3(c*math.cos(self.yaw),c*math.sin(self.yaw),math.sin(self.pitch)))
        from footballcoach.orders import _continue_current_motion
        player.desired_direction,player.desired_speed_mode=_continue_current_motion(player,match,sprint=True)
        return True
def trial(a):
    (arm,mode),seed=a; BR=mode=='rules'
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
        rows=[]; n=0; import random
        while True:
            if n>=6 and n%6==0 and m.ball.possessed_by=="attacker" and len(rows)<16:
                A=m.player_by_id("attacker"); B=m.player_by_id("attacker_2")
                sg=rules._sign(A); beyond=rules._beyond_line(B,m); gx=sg*m.pitch.half_length; base=(seed*1000+n)*1000
                row=dict(t=round(n*.04,2),tick=n,sign=sg,beyond=beyond,
                    players={p.player_id:dict(x=p.position.x,y=p.position.y,vx=p.velocity.x,vy=p.velocity.y,h=float(p.heading_rad) if hasattr(p,"heading_rad") else None,st=p.stamina,at={k:float(v) for k,v in dataclasses.asdict(p.attributes).items() if isinstance(v,(int,float))}) for p in m.players},
                    ball=[m.ball.position.x,m.ball.position.y,m.ball.velocity.x,m.ball.velocity.y])
                if beyond<0:
                    q=random.Random(base); C=[]
                    def rnd():
                        ahead,side=q.uniform(-3,18),q.uniform(-8,8); ux,uy=gx-B.position.x,-B.position.y; L=math.hypot(ux,uy) or 1; ux/=L; uy/=L
                        x=B.position.x+ahead*ux-side*uy; y=B.position.y+ahead*uy+side*ux
                        return RawKick(math.atan2(y-A.position.y,x-A.position.x),math.radians(q.uniform(0,4) if q.random()<.65 else q.uniform(8,40)),q.uniform(.12,.85))
                    tbs=[dataclasses.replace(rules.through_ball,arrival_speed_mps=float(ar),lead_scale=float(l),max_lead_s=min(float(c),rules.through_ball.max_lead_s),break_extra_angles_deg=tuple(cfg["break_extra_angles_deg"]))
                        for ar in {rules.through_ball.arrival_speed_mps,*cfg["extra_arrival_speeds_mps"]} for l in {rules.through_ball.lead_scale,*cfg["extra_lead_scales"]} for c in cfg["max_lead_candidates_s"]]
                    pl=[]
                    for brk in (False,True):
                        for tb,p in zip(tbs,plan_through_balls(A,B,m,tbs,brk)):
                            if p is not None and abs(p.aim_point.x)<=m.pitch.half_length-2: pl.append((rules._pass_unsafe_reason(A,p,m) is None,rules._chance(p.aim_point,A,m),tb,p,brk))
                    pl.sort(key=lambda z:(z[0],z[1]),reverse=True); kept=[]
                    for z in pl:
                        if all(z[3].aim_point.distance_to(k[3].aim_point)>2.5 for k in kept): kept.append(z)
                        if len(kept)==5: break
                    C=[PassOrder(target_position=B.position,target_player_id="attacker_2")]+[PassOrder(target_position=B.position,target_player_id="attacker_2",through_ball=z[2],receiver_breaks=z[4]) for z in kept]
                    while len(C)<48: C.append(rnd())
                    H=[[] for _ in C]; seedc=[0]
                    def play(idx,k,extra=0):
                        sp=[]
                        for i in idx:
                            for _ in range(k): sp.append((C[i],base+seedc[0],BR)); seedc[0]+=1
                        own=[]
                        for _ in range(extra): own.append((None,base+seedc[0],False)); seedc[0]+=1
                        R=forks(sp+own,base%(2**31)+seedc[0])
                        for a_,i in enumerate(idx): H[i]+=R[a_*k:(a_+1)*k]
                        return R[len(sp):]
                    sc=lambda i: sum((x is not None and x[0]=="goal")+.2*(x is not None and x[2]) for x in H[i])+1; sc_=lambda i:(sc(i)-1+.3)/(len(H[i])+1)
                    own1=play(range(48),2,16)
                    top=sorted(range(48),key=sc_,reverse=True)[:10]; par=[i for i in top if isinstance(C[i],RawKick)][:4] or top[:0]
                    for k in range(18):
                        if par: z=C[par[k%len(par)]]; C.append(RawKick(z.yaw+q.gauss(0,.06),min(.9,max(0,z.pitch+q.gauss(0,.05))),min(1,max(.08,z.power*math.exp(q.gauss(0,.15))))))
                        else: C.append(rnd())
                        H.append([])
                    play(top+list(range(48,66)),4)
                    top=sorted(range(66),key=sc_,reverse=True)[:5]; play(top,12)
                    G=lambda i: sum(x is not None and x[0]=="goal" for x in H[i])
                    best=max(top,key=lambda i:(G(i)+.5)/(len(H[i])+1))
                    R=forks([(C[best],base+500+i,BR) for i in range(FRESH)]+[(None,base+600+i,False) for i in range(FRESH)],base%(2**31)+501)
                    d_=lambda o: ["raw",round(o.yaw,4),round(o.pitch,4),round(o.power,4)] if isinstance(o,RawKick) else ["order",o.through_ball is not None and [o.through_ball.arrival_speed_mps,o.through_ball.lead_scale,o.through_ball.max_lead_s],o.receiver_breaks]
                    sm=lambda r:[None if x is None else [x[0],bool(x[2]),x[5]] for x in r]
                    row.update(C=[d_(o) for o in C],H=[sm(h) for h in H],best=best,own1=sm(own1),pas=sm(R[:FRESH]),own=sm(R[FRESH:]))
                rows.append(row)
            torch.manual_seed(seed*7+n)
            end=lp.step(); n+=1
            if end: break
        return dict(arm=arm,mode=mode,seed=seed,outcome=lp.last_outcome,last=m.ball.last_touched_by_player_id,rows=rows)
    except Exception: return traceback.format_exc()
if __name__=="__main__":
    N,P=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); res=[]
    jobs=[(tuple(a.split(':')),72000+i) for i in range(N) for a in sys.argv[4:]]
    with mp.get_context("spawn").Pool(P) as p:
        for r in p.imap_unordered(trial,jobs):
            if isinstance(r,str): print(r,flush=True); continue
            res.append(r)
            if len(res)%30==0: print(len(res),round(time.time()-t0),flush=True); json.dump(res,open(sys.argv[3],"w"))
    json.dump(res,open(sys.argv[3],"w")); print("done",len(res),round(time.time()-t0))
