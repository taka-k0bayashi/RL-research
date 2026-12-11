"""Independent confirmation and predeclared auxiliary-removal comparisons."""
import argparse,json,time,tomllib
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.auxiliary_rewards import learner as aux
from studies.reward_design.risky_corridor.safety_timing.environment import make_env,evaluate
from studies.reward_design.risky_corridor.safety_timing.run_experiment import inputs as parent_inputs
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def inputs():
    values=parent_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_auxiliary.py']:
        values[p.relative_to(ROOT).as_posix()]=sha(p)
    return values


def train(out,cfg,family,method,seed,dynamics,initial):
    start=time.perf_counter();torch.manual_seed(seed)
    policy=(aux.AuxiliaryPolicy() if family=='auxiliary' else aux.prior.Policy()).cuda()
    params=aux.prior.actor_parameters(policy)
    def optimizers():
        nets=list(policy.critic.parameters())
        if family=='auxiliary':nets+=list(policy.auxiliary_critic.parameters())
        return torch.optim.Adam(params,lr=cfg['learning_rate']),torch.optim.Adam(nets,lr=cfg['learning_rate'])
    actor,critic=optimizers();settings=dict(cfg,dynamics=dynamics)
    env=make_env(cfg['environments'],seed+100000,settings)
    if family=='auxiliary':env=aux.AuxiliaryEnvironment(env)
    torch.manual_seed(90000000+seed)
    write(out/'startup.json',dict(actual_device=str(next(policy.actor.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),
        parallelism=env.count,actor_optimizer_states=len(actor.state),critic_optimizer_states=len(critic.state)))
    ds=[];ev=[];deltas=[];state={};resets=[]
    total=cfg['updates']+(cfg['retention_updates'] if family=='auxiliary' else 0)
    if 'pilot_updates' in cfg:total=cfg['pilot_updates']
    def checkpoint(step):
        path=out/f'checkpoints/step{step}.npz';path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
    def assess(step):
        for noise in [0.,1.]:
            ev.append(dict(step=step,noise=noise,kind='actual',**evaluate(policy,cfg['evaluation_environments'],19000000+seed,settings,noise)))
        if family=='auxiliary' and step in [cfg['updates'],cfg['updates']+cfg['retention_updates']]:
            for speed in [4.5,6.]:
                ev.append(dict(step=step,noise=1.,kind=f'fixed{speed:g}',**evaluate(policy,cfg['evaluation_environments'],29000000+seed,settings,1.,fixed_speed=speed)))
    checkpoint(0);assess(0)
    for step in range(1,total+1):
        if family=='confirmation' and method=='staged' and step==cfg['confirmation_pretraining']+1:
            before=aux.prior.flatten(params).clone();actor,critic=optimizers()
            resets.append(dict(step=step,actor_states=len(actor.state),critic_states=len(critic.state),model_change=float((aux.prior.flatten(params)-before).norm())))
        data=aux.collect(policy,env) if family=='auxiliary' else aux.prior.collect(policy,env)
        if family=='auxiliary':
            alpha=aux.weight(method,initial,step,cfg)
            summary,delta=aux.update(policy,actor,critic,data,alpha,settings)
        else:
            rule='R0' if method=='staged' and step<=cfg['confirmation_pretraining'] else 'CPO' if method in ['staged','cold'] else method
            summary,delta,_,_=aux.prior.update(policy,actor,critic,data,rule,settings,state,110000000+seed*1000000+step*1000)
        ds.append(dict(step=step,main_steps=int(data['active'].sum()),main_failures=int(data['reward'][:,:,2].sum()),
            training_progress=float(data['reward'][:,:,0].sum(0).mean()*50),**summary))
        deltas.append(delta.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:checkpoint(step);assess(step)
    table(out/'diagnostics.csv',ds);table(out/'evaluation.csv',ev)
    np.savez_compressed(out/'deltas.npz',deltas=np.stack(deltas))
    record=dict(family=family,method=method,seed=seed,dynamics=dynamics,initial_weight=initial,updates=total,
        main_steps=sum(r['main_steps'] for r in ds),main_failures=sum(r['main_failures'] for r in ds),
        candidate_steps=sum(r.get('candidate_executed_steps',0) for r in ds),candidate_failures=sum(r.get('candidate_failures',0) for r in ds),
        audit_steps=sum(r['executed_steps'] for r in ev),audit_failures=sum(r['failure_count'] for r in ev),
        seconds=time.perf_counter()-start,optimizer_resets=resets,final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',record);return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['confirmation','auxiliary'],required=True)
    parser.add_argument('--method',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--dynamics',choices=['E1','bicycle'],default='E1');parser.add_argument('--weight',type=float,default=0.)
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required, no CPU fallback')
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    if a.family=='auxiliary':assert a.method in ['H0','H1','H2','H3'] and a.dynamics=='E1'
    else:assert a.method in ['R0','P10','cold','staged']
    if a.pilot:cfg.update(pilot_updates=4 if a.method=='staged' else 2,evaluation_environments=512,confirmation_pretraining=2)
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    write(a.output/'run.json',dict(config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0),torch_version=torch.__version__))
    record=train(a.output,cfg,a.family,a.method,a.seed,a.dynamics,a.weight)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file()})
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
