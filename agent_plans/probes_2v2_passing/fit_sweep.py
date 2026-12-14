"""Several fits of the SAME saved refit batch, each from the same start network (trainer set up by train.py itself).
usage: fit_sweep.py OUTDIR DATA.pt variants.json   (variants: {name: {distill_pretrain key: value, "_w": {"run":, "flight":, "ball":, "pass":, "cf":, "own":}}})"""
import sys,json,copy,torch,time
out,data_path,var=sys.argv[1:4]
import footballcoach.ai.ppo.distill_pretrain as dp, footballcoach.ai.scripts.train as tr
def sweep(trainer,phase_id,cfg=None,checkpoint_path=None):
    base={**dp.DEFAULTS,**dp.load_config()}; D=torch.load(data_path,weights_only=False); data,hold,rs=D["data"],D["hold"],D["ret_std"]
    trainer._role_bc_loss_overrides={}; trainer._role_bc_train_frozen_heads=False; trainer._role_bc_groups=["other"]
    nets=(trainer.decision_net,trainer.execution_net); start=[{n:q.detach().clone() for n,q in net.named_parameters()} for net in nets]; kw0=data["kl_w"].clone(); print("rows",len(kw0),"pass",int((data["bc_pass"]>0).sum()),"run",int((data["bc_run"]>0).sum()),flush=True)
    loose=data["obs"]["ball_feat"][:,dp._ball_field("is_loose")]>.5; run=data["bc_run"]>0; ps=data["bc_pass"]>0; cf=data["is_cf"]; ball=~cf&~ps&(kw0>1.5)&~run
    for name,v in json.load(open(var)).items():
        with torch.no_grad():
            for net,st in zip(nets,start):
                for n,q in net.named_parameters(): q.copy_(st[n])
        c={**base,**{k:x for k,x in v.items() if k!="_w"}}; w=kw0.clone(); W=v.get("_w",{})
        for k,m in (("run",run&~loose),("flight",run&loose),("ball",ball),("pass",ps),("cf",cf)):
            if k in W: w[m]=W[k]
        if "own" in W: w[~run&~ps&~ball&~cf]=W["own"]
        data["kl_w"]=w; params=[p for n_ in (trainer.decision_net,trainer.execution_net) for p in n_.parameters() if p.requires_grad]
        opt=torch.optim.Adam(params,lr=float(c["lr"]),eps=1e-5); t0=time.time(); torch.manual_seed(0); E=int(c["epochs"])
        def after(ep,kl,bc,va):
            if ep+1 in (E//2,E): print(f"{name} ep{ep+1} {time.time()-t0:.0f}s kl={kl:.2f} value={va:.3f} | held {dp.holdout_line(dp.group_report(trainer,hold,4000))}\n    run: {dp.run_report_line(trainer,hold,4000)}\n    pass: {dp.pass_report_line(trainer,hold,4000)} | no-pass {dp.on_ball_kick_line(trainer,hold,4000)}",flush=True)
        dp.fit_cycle(trainer,opt,params,[data],rs,c,0.0,0,after); trainer._save_checkpoint_to(__import__("pathlib").Path(out)/f"sweep_{name}.pt")
    data["kl_w"]=kw0
dp.distill_pretrain=sweep
sys.argv=["train","--phase","2","--phase-mix","1:0.35,2:0.65","--checkpoint","checkpoints/phase2_run87/checkpoint211.pt","--checkpoint-dir",out,"--distill-pretrain-only"]
if __name__=="__main__": tr.main()
