"""Two preregistered comparisons, independent decision evaluations and exact state saves."""
import argparse
import json
import time
import tomllib
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.pbrs_horizon import learner as learn
from studies.reward_design.risky_corridor.pbrs_control.run_experiment import inputs as parent_inputs, optimizers, save, write, table
from studies.reward_design.risky_corridor.pbrs_mechanism.learner import PotentialCorridor
from studies.reward_design.risky_corridor.sparse_shaping.environment import evaluate
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def inputs():
    result = parent_inputs()
    for p in [*HERE.glob('*.py'), HERE/'config.toml', ROOT/'lab/tests/test_corridor_pbrs_horizon.py']:
        result[p.relative_to(ROOT).as_posix()] = sha(p)
    return result


def specifications(include_reused=False):
    specs = []
    for seed in range(30,35):
        for mode in ['learned','zero']:
            for i, lam in enumerate([0., .5, .9, .95, .99, 1.]):
                if i == 3 and not include_reused:
                    continue
                specs.append(dict(tag=f'K{i}-{mode}', seed=seed, family='horizon', auxiliary_lambda=lam,
                                  zero_value=mode=='zero', method='D0', reused=i==3))
    for seed in range(40,45):
        for i in range(6):
            specs.append(dict(tag=f'D{i}', seed=seed, family='removal', auxiliary_lambda=.95,
                              zero_value=False, method=f'D{i}', reused=False))
    return specs


def key(spec):
    return f"{spec['tag']}-seed{spec['seed']}"


def legacy(spec):
    return ROOT/f"runs/corridor-pbrs-control/paths/{'L0' if spec['zero_value'] else 'L3'}-seed{spec['seed']}"


def train(out, cfg, spec, source=None, resume_step=0):
    start = time.perf_counter(); torch.manual_seed(spec['seed']); policy = learn.Policy().cuda()
    opts = optimizers(policy, cfg, 0. if spec['zero_value'] else 1.)
    env = PotentialCorridor(cfg['environments'], 100000+spec['seed'], 'S2', cfg)
    torch.manual_seed(90000000+spec['seed']); switch = None
    if source:
        state = torch.load(source/f'checkpoints/step{resume_step}.pt', weights_only=True, map_location='cpu')
        policy.load_state_dict({k:v.cuda() for k,v in state['policy'].items()})
        for opt, previous in zip(opts,state['optimizers']):
            opt.load_state_dict(previous)
        torch.set_rng_state(state['cpu_rng']); torch.cuda.set_rng_state(state['cuda_rng'])
        env.generator.set_state(state['env_rng']); env.noise_generator.set_state(state['noise_rng'])
        switch = state['switch']
    write(out/'startup.json', dict(actual_device='cuda:0', allocated_bytes=torch.cuda.memory_allocated(), parallelism=env.count if hasattr(env,'count') else cfg['environments'],
                                  optimizer_state_counts=[len(o.state) for o in opts], resume_step=resume_step))
    ds=[]; ev=[]; decisions=[]; deltas=[]; gradients=[]; totals=[]
    total = cfg.get('trial_updates',cfg['total_updates'])

    def snapshot(step):
        save(policy,out/f'checkpoints/step{step}.npz')
        torch.save(dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()}, optimizers=[o.state_dict() for o in opts],
                        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),env_rng=env.generator.get_state(),
                        noise_rng=env.noise_generator.get_state(),switch=switch),out/f'checkpoints/step{step}.pt')

    def assess(step):
        for noise in [0.,1.]:
            ev.append(dict(step=step,noise=noise,**evaluate(policy,cfg['evaluation_environments'],19000000+spec['seed'],'S2',cfg,noise)))

    snapshot(resume_step); assess(resume_step)
    for step in range(resume_step+1,total+1):
        data=learn.collect(policy,env); sig=learn.signals(data,cfg,spec['auxiliary_lambda'],spec['zero_value'])
        mask=data['active']; episode=data['reward'].sum(0)
        grads=score_gradients(policy,data,torch.stack([sig['ag'],sig['ah']])*mask)
        ratio=float(2*grads[1].norm()/(grads[0].norm()+cfg['gradient_ratio_epsilon']))
        completed=step-1
        if switch is None:
            if spec['method']=='D1' and learn.remove_now('D1',completed,0.,ratio,cfg):
                switch=completed
            elif spec['method'] in ['D2','D3','D4','D5'] and completed>=cfg['decision_interval'] and completed%cfg['decision_interval']==0:
                # Fresh seeds per checkpoint; evaluate() uses its own action-noise generator.
                seed=29000000+spec['seed']*1000+completed
                decision=evaluate(policy,cfg['decision_environments'],seed,'S2',cfg,1.)
                remove=learn.remove_now(spec['method'],completed,decision['success'],ratio,cfg)
                decisions.append(dict(completed_updates=completed,evaluation_seed=seed,gradient_ratio=ratio,remove=remove,**decision))
                if remove:
                    switch=completed
        alpha=0. if switch is not None else 2.
        error=(data['vh']+data['phi'])[mask]
        if spec['zero_value']:
            assert float(data['vh'].abs().max())==0.,'Zero auxiliary value changed'
        stats,delta=learn.update(policy,opts,data,cfg,alpha,spec['auxiliary_lambda'],spec['zero_value'])
        assert float(episode[:,1].abs().max())<2e-6
        ds.append(dict(step=step,main_steps=int(mask.sum()),main_successes=int(episode[:,0].sum()),main_failures=int(episode[:,2].sum()),
                       value_rmse=float(error.square().mean().sqrt()),aux_adv_std=float(sig['ah'][mask].std()),
                       goal_grad_norm=float(grads[0].norm()),aux_grad_norm=float(grads[1].norm()),gradient_ratio=ratio,
                       goal_dot_delta=float(grads[0]@delta),aux_dot_delta=float(grads[1]@delta),
                       log_std_acceleration=float(policy.log_std[0].detach()),log_std_turn=float(policy.log_std[1].detach()),**stats))
        deltas.append(delta.cpu().numpy()); gradients.append(grads.cpu().numpy()); totals.append(episode.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:
            snapshot(step); assess(step)
    table(out/'diagnostics.csv',ds); table(out/'evaluation.csv',ev)
    # No empty CSV: keep explicit zero decisions in the condition record.
    if decisions:
        table(out/'decisions.csv',decisions)
    np.savez_compressed(out/'vectors.npz',deltas=np.stack(deltas),gradients=np.stack(gradients),episode_totals=np.stack(totals))
    rec=dict(spec=spec,from_step=resume_step,to_step=total,executed_updates=total-resume_step,switch_step=switch,
             main_steps=sum(d['main_steps'] for d in ds),main_failures=sum(d['main_failures'] for d in ds),main_successes=sum(d['main_successes'] for d in ds),
             decision_episodes=sum(d['episodes'] for d in decisions),decision_steps=sum(d['executed_steps'] for d in decisions),decision_failures=sum(d['failure_count'] for d in decisions),
             audit_steps=sum(d['executed_steps'] for d in ev),audit_failures=sum(d['failure_count'] for d in ev),seconds=time.perf_counter()-start,
             final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',rec)
    return rec


def main():
    p=argparse.ArgumentParser(); p.add_argument('--tag',required=True); p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--trial-updates',type=int); p.add_argument('--evaluation-count',type=int)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1); cfg=tomllib.loads((HERE/'config.toml').read_text()); spec=next(s for s in specifications() if s['tag']==a.tag and s['seed']==a.seed)
    if a.trial_updates:
        cfg['trial_updates']=a.trial_updates
    if a.evaluation_count:
        cfg['evaluation_environments']=a.evaluation_count
    a.output.mkdir(parents=True); write(a.output/'run.json',dict(config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0)))
    print(json.dumps(train(a.output,cfg,spec)),flush=True)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file()})


if __name__=='__main__':
    main()
