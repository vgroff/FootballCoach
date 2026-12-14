"""What must B do after a good pass? Same confirmed passes, B's behaviour varied; plus whole matches with less sampling noise.
usage: handover.py PROCS OUT.json"""
import collections,copy,json,math,multiprocessing as mp,sys,time,traceback
import numpy as np
from passval4 import ARMS,CK,RawKick
BARMS=["net","net kappa x30","net det","rules .24","rules .48","rules .72","rules 1.2","rules all"]; K=24
WH={"all sampled":("","",""),"move kappa x30, attackers":("kap","kap",""),"move kappa x30, everyone":("kap","kap","kap"),"deterministic attackers":("det","det",""),"deterministic everyone":("det","det","det")}
g=lambda l:np.mean([x is not None and x[0]=="goal" for x in l]); rc=lambda l:np.mean([bool(x and x[1]) for x in l])
def setup(arm,seed):
    import torch; torch.set_num_threads(1)
    from footballcoach.ui import scenarios as S
    d=next(x for x in S.SCENARIOS if x.key=="phase2_2v2_viewer")
    lp=S.ScenarioLoop(definition=d,kwargs=dict(checkpoint=CK,attacker_a="network",attacker_b="network",defender_ctrl="network",keeper_ctrl="network",random_trial=True,seed=seed,**ARMS[arm]),timeout_ticks=375,max_trials=1,linger_s=0.0)
    m=lp.match; m.dt_s=0.04
    for p in m.players: p.ai.decision_interval_ticks=6; p.ai._ticks_since_decision=6
    return d,lp,m,m.players[0].ai.sample_action_fn.__self__
def run_batch(L,tr):
    """L: dicts with c (loop), tag(player,f)->'' | 'kap' | 'det'; lockstep."""
    import torch
    from footballcoach.rules_ai import NeuralPlayerAI
    from footballcoach.ai.ppo.batched_rollout_worker import _stack_obs_dicts
    lk=tr.execution_net.move_dir_log_kappa
    while True:
        live=[f for f in L if not f["done"]]
        if not live: return
        G=collections.defaultdict(list)
        for f in live:
            mm=f["c"].match; due=[p for p in mm.players if isinstance(p.ai,NeuralPlayerAI) and p.ai.is_due_for_decision()]; f["skip"]=bool(due)
            if due: mm.advance_state_timers()
            for p in due: G[f["tag"](p,f)].append((p.ai.prepare(p,mm,0),p.ai))
        for tag,z in G.items():
            if tag=="kap": lk.data+=math.log(30)
            for (_,ai),r in zip(z,tr._sample_action_batch(_stack_obs_dicts([o for o,_ in z]),deterministic=tag=="det")): ai._precomputed_result=r
            if tag=="kap": lk.data-=math.log(30)
        for f in live:
            mm=f["c"].match; end=f["c"].step(skip_state_timers=f["skip"]); f["n"]+=1; h=mm.ball.possessed_by
            if h=="attacker_2": f["rec"]=True
            if f.get("net") is not None and h!="attacker": f["A"].ai=f["net"]; f["A"].current_order=None; f["net"]._ticks_since_decision=6; f["net"].last_transition=None; f["net"]=None
            if end: f["done"]=True; f["res"]=(f["c"].last_outcome,f["rec"],f["n"])
            elif f["n"]>15 and f.get("net") is not None: f["done"]=True; f["res"]=None
def job(a):
    try:
        import torch
        if a[0]=="pass":
            from footballcoach.ai.eval.hybrid_players import RulesUntilPossessionAI
            from footballcoach.rules_ai import StopWhenIdleAI,retime_rules_ais
            class Timed(RulesUntilPossessionAI):
                T=9e9; t0=0.
                def commit(s,player,match,tt):
                    if not s.switched and match.time_s-s.t0>=s.T-1e-6: s.switched=True; s._handover=True; s._ticks_since_decision=s.decision_interval_ticks
                    super().commit(player,match,tt)
            _,arm,mode,seed,rows=a; d,lp,m,tr=setup(arm,seed); n=0; out=[]
            for r in rows:
                while n<r["tick"]: torch.manual_seed(seed*7+n); assert not lp.step(); n+=1
                B=m.player_by_id("attacker_2"); assert abs(B.position.x-r["players"]["attacker_2"]["x"])<1e-6,"replay differs"
                L=[]
                for bi,ba in enumerate(BARMS):
                    for i in range(K):
                        c=copy.deepcopy(lp,memo={id(tr):tr,id(d):d}); mm=c.match; mm.rng.seed(seed*10**6+n*1000+7*i+3)
                        A=mm.player_by_id("attacker"); B=mm.player_by_id("attacker_2"); net=A.ai; A.ai=StopWhenIdleAI(); A.current_order=RawKick(*r["C"][r["best"]][1:])
                        if ba.startswith("rules"):
                            o=B.ai; B.ai=Timed(o.sample_action_fn,decision_interval_ticks=6,max_episode_s=o.max_episode_s,task_phase=o.task_phase); B.ai._episode_ticks=o._episode_ticks; B.ai.t0=mm.time_s; B.current_order=None
                            if ba!="rules all": B.ai.T=float(ba.split()[1])
                            retime_rules_ais(mm)
                        w={"net kappa x30":"kap","net det":"det"}.get(ba,"")
                        L.append(dict(c=c,A=A,net=net,n=0,rec=False,done=False,res=None,ba=ba,tag=(lambda p,f,w=w:w if p.player_id=="attacker_2" and not f["rec"] else "")))
                torch.manual_seed(seed+n); run_batch(L,tr)
                out.append({ba:[f["res"] for f in L if f["ba"]==ba] for ba in BARMS})
            return ("pass",arm,mode,seed,out)
        _,arm,wh,seeds=a; L=[]; tg=WH[wh]
        for s in seeds:
            d,lp,m,tr=setup(arm,s); L.append(dict(c=lp,n=0,rec=False,done=False,res=None,tag=lambda p,f:tg[{"attacker":0,"attacker_2":1}.get(p.player_id,2)]))
        torch.manual_seed(seeds[0]); run_batch(L,tr); return ("whole",arm,wh,seeds[0],[f["res"] for f in L])
    except Exception: return traceback.format_exc()
if __name__=="__main__":
    P=int(sys.argv[1]); jobs=[]
    for t in json.load(open(S4:=sys.argv[3])):
        w=[r for r in t["rows"] if "C" in r and r["C"][r["best"]][0]=="raw" and g(r["H"][r["best"]])-g(r["own1"])>.15 and rc(r["H"][r["best"]])>=.6][:2]
        if w: jobs.append(("pass",t["arm"],t["mode"],t["seed"],w))
    for arm in ("training","viewer"):
        for wh in WH:
            for i in range(0,800,40): jobs.append(("whole",arm,wh,list(range(95000+i,95040+i))))
    R=[]
    with mp.get_context("spawn").Pool(P) as p:
        for r in p.imap_unordered(job,jobs):
            if isinstance(r,str): print(r,flush=True)
            else: R.append(r)
    json.dump(R,open(sys.argv[2],"w"))
    ci=lambda v:f"{100*np.mean(v):.0f}±{196*np.std(v)/len(v)**.5:.0f}"
    for key in sorted({r[1:3] for r in R if r[0]=="pass"}):
        rows=[x for r in R if r[0]=="pass" and r[1:3]==key for x in r[4]]; print("\npasses found with",key,len(rows))
        for ba in BARMS: print(f"   {ba:15s} received {100*np.mean([rc(x[ba]) for x in rows]):.0f}%  goal {ci([g(x[ba]) for x in rows])}   vs net {ci([g(x[ba])-g(x['net']) for x in rows])}")
    for arm in ("training","viewer"):
        print("\nwhole matches",arm)
        for wh in WH:
            z=[x for r in R if r[0]=="whole" and r[1:3]==(arm,wh) for x in r[4]]; oc=collections.Counter(x[0] for x in z); print(f"   {wh:28s} n={len(z)} goal {ci([x[0]=='goal' for x in z])}  B touched {100*np.mean([x[1] for x in z]):.1f}%",{k:round(100*v/len(z)) for k,v in oc.most_common()})
