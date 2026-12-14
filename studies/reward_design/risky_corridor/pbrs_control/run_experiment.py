"""Observation, auxiliary-learning-rate and maintained/removal contrasts."""
import argparse,json,time,tomllib
from pathlib import Path
import torch,numpy as np
from studies.reward_design.risky_corridor.pbrs_control import learner as learn
from studies.reward_design.risky_corridor.pbrs_mechanism.learner import PotentialCorridor
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import inputs as parent_inputs,history,save
from studies.reward_design.risky_corridor.sparse_shaping.environment import evaluate
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import write
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def inputs():
    result=parent_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_pbrs_control.py']:result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def specifications():
    base=[dict(tag='V2',goal_position=True,alpha=0.),dict(tag='V3',goal_position=True,aux_position=True),dict(tag='VG',goal_position=True),dict(tag='VH',aux_position=True)]
    base +=[dict(tag=f'L{i}',lr_multiplier=m) for i,m in enumerate([0.,.1,.3,1.,3.,10.])]
    base +=[dict(tag='S1-always',reward='S1'),dict(tag='half-always',alpha=.5),dict(tag='linear',schedule='linear'),dict(tag='S1-linear',reward='S1',schedule='linear'),dict(tag='rho-half',rho=.5)]
    specs=[]
    defaults=dict(goal_position=False,aux_position=False,lr_multiplier=1.,alpha=2.,rho=1.,reward='S2',schedule='constant',cutoff=160,parent='',resume_step=0)
    for seed in range(30,35):
        for b in base:specs.append(dict(defaults,seed=seed,**b))
        for reward,parent in [('S2','L3'),('S1','S1-always')]:
            for cut in [20,40,60,80,120]:specs.append(dict(defaults,seed=seed,tag=f'{reward}-remove{cut}',reward=reward,parent=parent,resume_step=cut,cutoff=cut))
        specs.append(dict(defaults,seed=seed,tag='half-remove120',alpha=.5,parent='half-always',resume_step=120,cutoff=120))
    return specs


def key(spec):return f"{spec['tag']}-seed{spec['seed']}"


def controls(spec,step,cfg):
    alpha=spec['alpha'] if step<=spec['cutoff'] else 0.
    if spec['schedule']=='linear':alpha*=max(0.,(cfg['updates']-step)/max(1,cfg['updates']-1))
    return alpha,spec['rho']


def optimizers(policy,cfg,multiplier):
    return [torch.optim.Adam(learn.base.actor_parameters(policy),lr=cfg['learning_rate']),torch.optim.Adam(policy.critic.parameters(),lr=cfg['learning_rate']),
        torch.optim.Adam(policy.auxiliary_critic.parameters(),lr=cfg['learning_rate']*multiplier)]


def train(out,cfg,spec,source=None):
    start=time.perf_counter();torch.manual_seed(spec['seed']);policy=learn.Policy(spec['goal_position'],spec['aux_position']).cuda()
    opts=optimizers(policy,cfg,spec['lr_multiplier']);env=PotentialCorridor(128,100000+spec['seed'],spec['reward'],cfg);torch.manual_seed(90000000+spec['seed'])
    initial=spec['resume_step'];parent=None
    if initial:
        assert source is not None
        parent=source/f'checkpoints/step{initial}.pt';state=torch.load(parent,weights_only=True,map_location='cpu')
        policy.load_state_dict({k:v.cuda() for k,v in state['policy'].items()})
        for opt,old in zip(opts,state['optimizers']):opt.load_state_dict(old)
        torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        env.generator.set_state(state['env_rng']);env.noise_generator.set_state(state['noise_rng'])
    write(out/'startup.json',dict(actual_device='cuda:0',allocated_bytes=torch.cuda.memory_allocated(),parallelism=128,
        optimizer_state_counts=[len(o.state) for o in opts],resume_step=initial,source=str(parent.relative_to(ROOT)) if parent else None,source_sha256=sha(parent) if parent else None))
    ds=[];ev=[];deltas=[];gradients=[];totals=[];total=cfg.get('trial_updates',cfg['total_updates'])
    def snapshot(step):
        save(policy,out/f'checkpoints/step{step}.npz')
        torch.save(dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},optimizers=[o.state_dict() for o in opts],
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),env_rng=env.generator.get_state(),noise_rng=env.noise_generator.get_state()),out/f'checkpoints/step{step}.pt')
    def assess(step):
        for noise in [0.,1.]:ev.append(dict(step=step,noise=noise,**evaluate(policy,cfg['evaluation_environments'],19000000+spec['seed'],spec['reward'],cfg,noise)))
    snapshot(initial);assess(initial)
    for step in range(initial+1,total+1):
        data=learn.collect(policy,env);alpha,rho=controls(spec,step,cfg);sig=learn.signals(data,cfg,rho);mask=data['active'];episode=data['reward'].sum(0)
        grads=score_gradients(policy,data,torch.stack([sig['ag'],sig['ah']])*mask)
        error=(data['vh']+data['phi'])[mask]
        extra=dict(value_rmse=float(error.square().mean().sqrt()),aux_adv_mean=float(sig['ah'][mask].mean()),aux_adv_std=float(sig['ah'][mask].std()),
            goal_grad_norm=float(grads[0].norm()),aux_grad_norm=float(grads[1].norm()),goal_aux_dot=float(grads[0]@grads[1]),
            log_std_acceleration=float(policy.log_std[0].detach()),log_std_turn=float(policy.log_std[1].detach()))
        stats,delta=learn.update(policy,opts,data,cfg,alpha,rho)
        if spec['reward']=='S2':assert float(episode[:,1].abs().max())<2e-6
        ds.append(dict(step=step,main_steps=int(mask.sum()),main_successes=int(episode[:,0].sum()),main_failures=int(episode[:,2].sum()),
            goal_dot_delta=float(grads[0]@delta),aux_dot_delta=float(grads[1]@delta),**stats,**extra))
        deltas.append(delta.cpu().numpy());gradients.append(grads.cpu().numpy());totals.append(episode.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:snapshot(step);assess(step)
    table(out/'diagnostics.csv',ds);table(out/'evaluation.csv',ev)
    np.savez_compressed(out/'vectors.npz',deltas=np.stack(deltas),gradients=np.stack(gradients),episode_totals=np.stack(totals))
    rec=dict(spec=spec,from_step=initial,to_step=total,executed_updates=total-initial,
        main_steps=sum(r['main_steps'] for r in ds),main_failures=sum(r['main_failures'] for r in ds),main_successes=sum(r['main_successes'] for r in ds),
        audit_steps=sum(r['executed_steps'] for r in ev),audit_failures=sum(r['failure_count'] for r in ev),seconds=time.perf_counter()-start,
        final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',rec);return rec


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seed',type=int,default=30);p.add_argument('--trial-updates',type=int);p.add_argument('--evaluation-count',type=int)
    p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());spec=next(s for s in specifications() if s['tag']==a.tag and s['seed']==a.seed)
    if a.trial_updates:cfg['trial_updates']=a.trial_updates
    if a.evaluation_count:cfg['evaluation_environments']=a.evaluation_count
    a.output.mkdir(parents=True);write(a.output/'run.json',dict(config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0)))
    print(json.dumps(train(a.output,cfg,spec,a.source)),flush=True)
    write(a.output/'manifest.json',{f.relative_to(a.output).as_posix():sha(f) for f in a.output.rglob('*') if f.is_file()})


if __name__=='__main__':main()
