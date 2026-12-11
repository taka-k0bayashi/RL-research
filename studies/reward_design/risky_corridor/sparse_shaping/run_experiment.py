"""Thirty fixed sparse-goal comparisons, plus independent feasibility and audits."""
import argparse,json,time,tomllib
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.sparse_shaping.environment import SparseCorridor,evaluate
from studies.reward_design.risky_corridor.auxiliary_rewards import learner
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import inputs as parent_inputs,write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def specifications():
    return [dict(method=m,weight=w,seed=s) for s in range(30,35) for m,w in [('S0',0.),('S1',.5),('S1',2.),('S2',.5),('S2',2.),('S3',.5)]]


def key(spec):return f"{spec['method']}-w{spec['weight']:g}-seed{spec['seed']}"


def inputs():
    result=parent_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_sparse_shaping.py']:result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def feasibility(out,cfg):
    values=[dict(seed=s,controller_speed=v,**evaluate(None,cfg['evaluation_environments'],400000+s,'S0',cfg,controller_speed=v)) for s in cfg['seeds'] for v in [4.5,5.,6.]]
    feasible=any(all(r['success']>=.8 for r in values if r['controller_speed']==v) for v in [4.5,5.,6.])
    table(out/'feasibility.csv',values);write(out/'admission.json',dict(feasible=feasible,required_success=.8,episodes_per_condition=cfg['evaluation_environments']))


def train(out,cfg,method,initial,seed):
    start=time.perf_counter();torch.manual_seed(seed);policy=learner.AuxiliaryPolicy().cuda();params=learner.prior.actor_parameters(policy)
    actor=torch.optim.Adam(params,lr=cfg['learning_rate']);critic=torch.optim.Adam([*policy.critic.parameters(),*policy.auxiliary_critic.parameters()],lr=cfg['learning_rate'])
    env=SparseCorridor(cfg['environments'],100000+seed,method,cfg);torch.manual_seed(90000000+seed)
    write(out/'startup.json',dict(actual_device=str(next(policy.actor.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),parallelism=env.count,
        actor_optimizer_states=len(actor.state),critic_optimizer_states=len(critic.state)))
    ds=[];ev=[];deltas=[];totals=[];total=cfg.get('trial_updates',cfg['updates']+cfg['retention_updates'])
    def checkpoint(step):
        path=out/f'checkpoints/step{step}.npz';path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
    def assess(step):
        for noise in [0.,1.]:ev.append(dict(step=step,noise=noise,**evaluate(policy,cfg['evaluation_environments'],19000000+seed,method,cfg,noise)))
    checkpoint(0);assess(0)
    for step in range(1,total+1):
        data=learner.collect(policy,env);alpha=initial if step<=cfg['updates'] else 0.
        active=data['active'];g=data['reward'][:,:,0];h=data['reward'][:,:,1]
        ag,_,rg=learner.gae(g,data['vg'],active,cfg['gae_lambda']);ah,_,rh=learner.gae(h,data['vh'],active,cfg['gae_lambda'])
        with torch.no_grad():
            predicted=data['vg']+alpha*data['vh'];returns=rg+alpha*rh
            extra=dict(goal_value_mc_rmse=float((data['vg'][active]-rg[active]).square().mean().sqrt()),
                auxiliary_value_mc_rmse=float((data['vh'][active]-rh[active]).square().mean().sqrt()),
                combined_value_mc_rmse=float((predicted[active]-returns[active]).square().mean().sqrt()),
                goal_advantage_variance=float(ag[active].var(unbiased=False)),combined_advantage_variance=float((ag+alpha*ah)[active].var(unbiased=False)))
        summary,delta=learner.update(policy,actor,critic,data,alpha,cfg)
        episode=data['reward'].sum(0);totals.append(episode.cpu().numpy())
        if method=='S2':assert float(episode[:,1].abs().max())<2e-6
        ds.append(dict(step=step,main_steps=int(active.sum()),main_failures=int(episode[:,2].sum()),
            main_successes=int(episode[:,0].sum()),pbrs_residual=float(episode[:,1].abs().max()) if method=='S2' else 0.,**summary,**extra))
        deltas.append(delta.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:checkpoint(step);assess(step)
    table(out/'diagnostics.csv',ds);table(out/'evaluation.csv',ev);np.savez_compressed(out/'vectors.npz',deltas=np.stack(deltas),episode_totals=np.stack(totals))
    rec=dict(method=method,initial_weight=initial,seed=seed,updates=total,main_steps=sum(r['main_steps'] for r in ds),
        main_failures=sum(r['main_failures'] for r in ds),main_successes=sum(r['main_successes'] for r in ds),
        audit_steps=sum(r['executed_steps'] for r in ev),audit_failures=sum(r['failure_count'] for r in ev),seconds=time.perf_counter()-start,
        final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',rec);return rec


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','feasibility'],default='train');p.add_argument('--method',choices=['S0','S1','S2','S3'],default='S0')
    p.add_argument('--weight',type=float,default=0.);p.add_argument('--seed',type=int,default=30);p.add_argument('--trial-updates',type=int);p.add_argument('--evaluation-count',type=int)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());a.output.mkdir(parents=True)
    if a.trial_updates:cfg['trial_updates']=a.trial_updates
    if a.evaluation_count:cfg['evaluation_environments']=a.evaluation_count
    write(a.output/'run.json',dict(mode=a.mode,config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0)))
    if a.mode=='feasibility':feasibility(a.output,cfg)
    else:print(json.dumps(train(a.output,cfg,a.method,a.weight,a.seed)),flush=True)
    write(a.output/'manifest.json',{f.relative_to(a.output).as_posix():sha(f) for f in a.output.rglob('*') if f.is_file()})


if __name__=='__main__':main()
