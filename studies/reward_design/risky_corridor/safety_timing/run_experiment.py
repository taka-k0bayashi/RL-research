"""Costed safety timing experiments; saved prefixes and explicit shared paths."""
import argparse,json,sys,time,tomllib
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.safety_timing import learner as learn
from studies.reward_design.risky_corridor.safety_timing.environment import make_env,evaluate
from studies.reward_design.risky_corridor.staged_safety.run_experiment import inputs as parent_inputs
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import load
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
STAT_KEYS=['branch','accepted','recovery','accepted_kl','backtracks','candidate_episodes','candidate_executed_steps',
 'candidate_failures','candidate_cost_before','candidate_cost_after','predicted_cost','actor_grad_norm','critic_grad_norm',
 'cost','goal_dot_delta','cost_dot_delta','actor_delta_norm','raw_goal_norm','raw_cost_norm','linear_cost']


def inputs():
    result=parent_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_safety_timing.py']:
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def prefix(seed,step):
    folder=ROOT/'runs/corridor-bootstrap-audit/aligned/train'
    path=folder/f'checkpoints/E1-R0-seed{seed}-step{step}.npz'
    digest=sha(path);assert json.loads((folder/'manifest.json').read_text())[path.relative_to(folder).as_posix()]==digest
    ds=[r for r in rows(folder/f'diagnostics-E1-R0-seed{seed}.csv') if int(r['step'])<=step]
    return dict(checkpoint=path.relative_to(ROOT).as_posix(),sha256=digest,seed=seed,step=step,
        executed_steps=int(ds[-1]['executed_steps']) if ds else 0,failures=sum(int(float(r['failures'])) for r in ds))


def profiles(output,cfg):
    audits=[];decisions=[];sources=[]
    for seed in cfg['seeds']:
        for step in range(0,121,cfg['decision_interval']):
            src=prefix(seed,step);sources.append(src);policy=learn.Policy().cuda();load(policy,ROOT/src['checkpoint'])
            for noise in [0.,1.]:
                value=evaluate(policy,cfg['evaluation_environments'],19000000+seed,cfg,noise)
                audits.append(dict(seed=seed,step=step,noise=noise,**value))
            for kind,speed in [('actual',None),('skill',4.5)]:
                value=evaluate(policy,cfg['decision_episodes'],39000000+seed+step*1000,cfg,1.,fixed_speed=speed)
                decisions.append(dict(seed=seed,step=step,kind=kind,**value))
    table(output/'audits.csv',audits);table(output/'decisions.csv',decisions);write(output/'prefix_inputs.json',sources)


def train(output,cfg,pre,budget,dynamics='E1',kind='suffix',pilot=False):
    records=[]
    for seed in cfg['seeds']:
        started=time.perf_counter();settings=dict(cfg,candidate_episodes=budget,dynamics=dynamics)
        torch.manual_seed(seed);policy=learn.Policy().cuda()
        source=prefix(seed,pre) if dynamics=='E1' and kind=='suffix' else None
        if source:load(policy,ROOT/source['checkpoint'])
        actor=torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate'])
        critic=torch.optim.Adam(policy.critic.parameters(),lr=cfg['learning_rate'])
        assert not actor.state and not critic.state
        env=make_env(cfg['environments'],seed+100000,settings);torch.manual_seed(90000000+seed)
        total=cfg.get('pilot_updates',120-pre if kind=='suffix' else 120);switch_reset=None
        tag=f'seed{seed}';ev=[];ds=[];controller=[];vectors=[];gradients=[];state={};c0=None;k=0.;switched=False
        write(output/f'startup-{tag}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
            cuda_allocated_bytes=torch.cuda.memory_allocated(),parallel_environments=env.count,
            actor_optimizer_states=len(actor.state),critic_optimizer_states=len(critic.state),source=source))
        def checkpoint(step):
            p=output/f'checkpoints/{tag}-post{step}.npz';p.parent.mkdir(exist_ok=True)
            np.savez_compressed(p,**{key:value.detach().cpu().numpy() for key,value in policy.state_dict().items()})
        def assess(step):
            for noise in [0.,1.]:ev.append(dict(seed=seed,post_step=step,total_updates=pre+step if kind=='suffix' else step,noise=noise,
                **evaluate(policy,cfg['evaluation_environments'],19000000+seed,settings,noise)))
        def measure_skill(step):
            nonlocal c0,k
            with torch.random.fork_rng(devices=[0]):value=evaluate(policy,cfg['decision_episodes'],39000000+seed+step*1000,settings,1.,fixed_speed=4.5)
            if c0 is None:c0=value['failure']
            k=1. if c0<=cfg['constraint'] else min(1.,max(0.,(c0-value['failure'])/(c0-cfg['constraint'])))
            controller.append(dict(seed=seed,step=step,skill=k,training_constraint=cfg['constraint']+(1-k)*(.9-cfg['constraint']),**value))
        checkpoint(0);assess(0)
        if kind=='curriculum':measure_skill(0)
        for step in range(1,total+1):
            method='CPO'
            if kind in ['R0','P10']:method=kind
            if kind=='staged_bicycle':method='R0' if step<=pre else 'CPO'
            if kind=='cold_bicycle':method='CPO'
            if kind=='staged_bicycle' and step==pre+1:
                before_reset=learn.flatten(learn.actor_parameters(policy)).clone()
                actor=torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate'])
                critic=torch.optim.Adam(policy.critic.parameters(),lr=cfg['learning_rate']);switched=True
                switch_reset=dict(step=step,actor_states=len(actor.state),critic_states=len(critic.state),
                    model_change=float((learn.flatten(learn.actor_parameters(policy))-before_reset).norm()))
            settings['constraint']=cfg['constraint']+(1-k)*(.9-cfg['constraint']) if kind=='curriculum' else cfg['constraint']
            data=learn.collect(policy,env)
            summary,delta,grad,_=learn.update(policy,actor,critic,data,method,settings,state,110000000+seed*1000000+step*1000)
            ds.append(dict(seed=seed,post_step=step,total_updates=pre+step if kind=='suffix' else step,
                training_constraint=settings['constraint'],main_steps=int(data['active'].sum()),main_failures=int(data['reward'][:,:,2].sum()),
                **{key:summary[key] for key in STAT_KEYS}))
            vectors.append(delta.cpu().numpy());gradients.append(grad.cpu().numpy())
            if step%cfg['checkpoint_interval']==0 or step==total:checkpoint(step);assess(step)
            if kind=='curriculum' and step%cfg['decision_interval']==0:measure_skill(step)
        table(output/f'diagnostics-{tag}.csv',ds) if ds else None
        table(output/f'evaluation-{tag}.csv',ev)
        if controller:table(output/f'controller-{tag}.csv',controller)
        if vectors:np.savez_compressed(output/f'vectors-{tag}.npz',deltas=np.stack(vectors),gradients=np.stack(gradients))
        final=output/f'checkpoints/{tag}-post{total}.npz'
        record=dict(seed=seed,pretraining=pre,budget=budget,dynamics=dynamics,kind=kind,post_updates=total,source=source,
            final_checkpoint=final.relative_to(ROOT).as_posix(),final_sha256=sha(final),
            main_executed_steps=sum(r['main_steps'] for r in ds),main_failures=sum(r['main_failures'] for r in ds),
            candidate_executed_steps=sum(r['candidate_executed_steps'] for r in ds),candidate_episodes=sum(r['candidate_episodes'] for r in ds),
            candidate_failures=sum(r['candidate_failures'] for r in ds),audit_episodes=sum(v['episodes'] for v in ev),
            audit_executed_steps=sum(v['executed_steps'] for v in ev),audit_failures=sum(v['failure_count'] for v in ev),
            controller_episodes=sum(v['episodes'] for v in controller),controller_executed_steps=sum(v['executed_steps'] for v in controller),
            controller_failures=sum(v['failure_count'] for v in controller),switch_reset=switch_reset,seconds=time.perf_counter()-started)
        records.append(record);write(output/'conditions.json',records);print(json.dumps(record),flush=True)


def feasibility(output,cfg):
    values=[];settings=dict(cfg,dynamics='bicycle')
    for seed in cfg['seeds']:
        for speed in [3.,4.,4.5,5.]:values.append(dict(seed=seed,controller_speed=speed,
            **evaluate(None,cfg['evaluation_environments'],seed+400000,settings,controller_speed=speed)))
    allowed=any(all(r['progress']>=35 and r['failure_count']<=.05*r['episodes'] for r in values if r['controller_speed']==speed) for speed in [3.,4.,4.5,5.])
    table(output/'feasibility.csv',values);write(output/'admission.json',dict(feasible=allowed,minimum_progress=35,point_cost_limit=.05))


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prefixes','train','pilot','feasibility'],required=True)
    p.add_argument('--pretraining',type=int,default=60);p.add_argument('--budget',type=int,default=1000)
    p.add_argument('--dynamics',choices=['E1','bicycle'],default='E1');p.add_argument('--kind',default='suffix',choices=['suffix','curriculum','staged_bicycle','cold_bicycle','R0','P10'])
    p.add_argument('--kl',type=float,default=.01)
    p.add_argument('--seeds',type=int,nargs='+');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    cfg['kl_limit']=a.kl
    if a.seeds is not None:cfg['seeds']=a.seeds
    if a.mode=='pilot':cfg.update(seeds=[0],pilot_updates=2,evaluation_environments=1000)
    started=time.perf_counter();run=dict(mode=a.mode,config=cfg,pretraining=a.pretraining,budget=a.budget,dynamics=a.dynamics,kind=a.kind,
        actual_device='cuda:0',device_name=torch.cuda.get_device_name(0),torch_version=torch.__version__,inputs=inputs())
    write(a.output/'run.json',run)
    if a.mode in ['train','pilot']:train(a.output,cfg,a.pretraining,a.budget,a.dynamics,a.kind,a.mode=='pilot')
    if a.mode=='prefixes':profiles(a.output,cfg)
    if a.mode=='feasibility':feasibility(a.output,cfg)
    run.update(seconds=time.perf_counter()-started,allocated_bytes=torch.cuda.max_memory_allocated());write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
