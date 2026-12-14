"""Strong pass search: at EVERY decision with A on the ball and B onside, ~66 kicks (yaw, pitch, power in the network's own
kick terms, plus planner passes) with successive halving + mutation; winner vs own play on fresh seeds.
usage: pass_search2.py MATCHES PROCS OUT.json arm:mode [arm:mode ...]   (mode net|rules = who makes B's runs in pass playouts)"""
import collections, copy, dataclasses, json, math, multiprocessing as mp, sys, time, traceback
CK="phase2_run87/checkpoint211.pt"
ARMS={"training":dict(tier_a="boosted",tier_b="boosted",tier_def="patsy",tier_gk="patsy",b_onside_depth_min_m=0.5,b_onside_depth_max_m=3.0,b_onside_prob=0.8),
      "viewer":dict(tier_a="championship",tier_b="premier_league",tier_def="premier_league",tier_gk="patsy")}
FRESH=32
def MIX(seed):
    import random
    q=random.Random(f'mix{seed}')
    return dict(ARMS['training'],tier_a=q.choice(['boosted','championship']),tier_b=q.choice(['boosted','championship','premier_league']),tier_def=q.choice(['patsy','championship','premier_league']))
import os
PESS=float(os.environ.get('PESS','1')); NEEDB=os.environ.get('NEEDB')=='1'; GEN=os.environ.get('GEN')=='1'
TH=float(os.environ.get('TH','0.1'))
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
        kw=dict(checkpoint=CK,attacker_a="network",attacker_b="network",defender_ctrl="network",keeper_ctrl="network",random_trial=True,seed=seed,**(MIX(seed) if arm=='mix' else ARMS[arm]))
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
        if os.environ.get("BPRE")=="1":
            B=m.player_by_id("attacker_2"); o=B.ai; B.ai=RulesUntilPossessionAI(o.sample_action_fn,decision_interval_ticks=6,max_episode_s=o.max_episode_s,task_phase=o.task_phase); B.current_order=None; retime_rules_ais(m)
        rows=[]; n=0; import random; row_done=[False]; import passmodel as PM
        while True:
            if n>=6 and n%6==0 and m.ball.possessed_by=="attacker" and len(rows)<16:
                A=m.player_by_id("attacker"); B=m.player_by_id("attacker_2")
                sg=rules._sign(A); beyond=rules._beyond_line(B,m); gx=sg*m.pitch.half_length; base=(seed*1000+n)*1000
                row=dict(t=round(n*.04,2),tick=n,sign=sg,beyond=beyond,
                    players={p.player_id:dict(x=p.position.x,y=p.position.y,vx=p.velocity.x,vy=p.velocity.y,h=float(p.heading_rad) if hasattr(p,"heading_rad") else None,st=p.stamina,at={k:float(v) for k,v in dataclasses.asdict(p.attributes).items() if isinstance(v,(int,float))}) for p in m.players},
                    ball=[m.ball.position.x,m.ball.position.y,m.ball.velocity.x,m.ball.velocity.y])
                if beyond<0 and not row_done[0]:
                    import numpy as np
                    z=PM.load_models()
                    sf,out=PM.state_feats(row); q=np.random.default_rng(base%(2**32)); N0=1500
                    ux,uy=gx-B.position.x,-B.position.y; L=math.hypot(ux,uy) or 1; ux/=L; uy/=L
                    ah,si=q.uniform(-3,18,N0),q.uniform(-8,8,N0); x=B.position.x+ah*ux-si*uy; y=B.position.y+ah*uy+si*ux
                    Y=np.arctan2(y-A.position.y,x-A.position.x); PI=np.radians(np.where(q.random(N0)<.65,q.uniform(0,4,N0),q.uniform(8,40,N0))); W=q.uniform(.12,.85,N0)
                    def score(Y,PI,W):
                        # average over small aim errors: prefer passes that stay good nearby
                        acc=[]
                        for dy in (-.04,0,.04):
                            k=PM.kick_feats(out,Y+dy,PI,W,sg,1); X=torch.tensor(np.concatenate([np.tile(np.append(sf,1. if BR else 0.).astype(np.float32),(len(Y),1)),k],1))
                            acc.append(torch.stack([torch.sigmoid(m(X)) for m in z[0]]))
                        E=torch.stack(acc).mean(0); p=E.mean(0)-PESS*E.std(0)
                        if NEEDB: p=torch.stack([p[:,0]-(E.mean(0)[:,1]<.5).float(),E.mean(0)[:,1]],1)
                        return p.numpy()
                    with torch.no_grad():
                        p=score(Y,PI,W); t_=np.argsort(-p[:,0])[:40]
                        Y=np.concatenate([Y[t_],np.repeat(Y[t_],10)+q.normal(0,.05,400)]); PI=np.concatenate([PI[t_],np.clip(np.repeat(PI[t_],10)+q.normal(0,.04,400),0,.7)]); W=np.concatenate([W[t_],np.clip(np.repeat(W[t_],10)*np.exp(q.normal(0,.12,400)),.1,.9)])
                        p=score(Y,PI,W); own=float(sum(torch.sigmoid(m(torch.tensor(sf)[None])) for m in z[1])/len(z[1]))
                    if GEN:
                        row_done[0]=False
                        if (n//6)%2==1: 
                            torch.manual_seed(seed*7+n); end=lp.step(); n+=1
                            if end: break
                            continue
                        od=np.argsort(-p[:,0]); pick=[]
                        for o_ in od:                       # diverse top picks
                            if all(abs(Y[o_]-Y[k])>.06 or abs(PI[o_]-PI[k])>.08 or abs(W[o_]/W[k]-1)>.2 for k in pick): pick.append(o_)
                            if len(pick)==24: break
                        C=[RawKick(float(Y[k]),float(PI[k]),float(W[k])) for k in pick]
                        reach=[k for k in np.argsort(-np.where(p[:,1]>.5,p[:,0],-1))[:60:6]]; C+=[RawKick(float(Y[k]),float(PI[k]),float(W[k])) for k in reach]
                        for _ in range(16):
                            ah,si=q.uniform(-3,18),q.uniform(-8,8); x=B.position.x+ah*ux-si*uy; y=B.position.y+ah*uy+si*ux
                            C.append(RawKick(math.atan2(y-A.position.y,x-A.position.x),math.radians(q.uniform(0,4) if q.random()<.65 else q.uniform(8,40)),float(q.uniform(.12,.85))))
                        sp=[(c_,base+i,BR) for i,c_ in enumerate(C*2)]+[(None,base+400+i,False) for i in range(16)]
                        R=forks(sp,base%(2**31)+7); sm=lambda r:[None if x is None else [x[0],bool(x[2]),x[5]] for x in r]; nc=len(C)
                        row.update(C=[["raw",c_.yaw,c_.pitch,c_.power] for c_ in C],H=[sm([R[i],R[i+nc]]) for i in range(nc)],own1=[],own=sm(R[2*nc:]),pmodel=[float(p[k,0]) for k in pick])
                        rows.append(row); torch.manual_seed(seed*7+n); end=lp.step(); n+=1
                        if end: break
                        continue
                    b=int(p[:,0].argmax()); row["margin"]=float(p[b,0]-own); row["pp"]=[float(v) for v in p[b]]; row["po"]=own
                    if row["margin"]>TH:
                        row_done[0]=True
                        R=forks([(RawKick(float(Y[b]),float(PI[b]),float(W[b])),base+500+i,BR) for i in range(FRESH)]+[(None,base+600+i,False) for i in range(FRESH)],base%(2**31)+501)
                        sm=lambda r:[None if x is None else [x[0],bool(x[2]),x[5]] for x in r]
                        row.update(kick=[float(Y[b]),float(PI[b]),float(W[b])],pas=sm(R[:FRESH]),own=sm(R[FRESH:]))
                        rows.append(row); break
                rows.append(row)
            torch.manual_seed(seed*7+n)
            end=lp.step(); n+=1
            if end: break
        return dict(arm=arm,mode=mode,seed=seed,outcome=lp.last_outcome,last=m.ball.last_touched_by_player_id,rows=rows)
    except Exception: return traceback.format_exc()
if __name__=="__main__":
    N,P=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); res=[]
    jobs=[(tuple(a.split(':')),int(os.environ['SEED0'])+i) for i in range(N) for a in sys.argv[4:]]
    with mp.get_context("spawn").Pool(P) as p:
        for r in p.imap_unordered(trial,jobs):
            if isinstance(r,str): print(r,flush=True); continue
            res.append(r)
            if len(res)%30==0: print(len(res),round(time.time()-t0),flush=True); json.dump(res,open(sys.argv[3],"w"))
    json.dump(res,open(sys.argv[3],"w")); print("done",len(res),round(time.time()-t0))
