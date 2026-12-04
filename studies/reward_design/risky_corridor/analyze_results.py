"""Separate task performance, fixed-speed steering probes and admission gates."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_experiment import ROOT,read,write,csv_write,digest,verify,episodes
from rl_lab.algorithms.risky_corridor_ppo import Policy
from rl_lab.envs.risky_corridor import RiskyCorridor


@torch.no_grad()
def steering_probe(policy,count,seed,speed):
    env=RiskyCorridor(count,'cuda:0',seed);env.reset();env.v.fill_(speed)
    reward=torch.zeros(count,3,device='cuda');length=torch.zeros(count,device='cuda');progress=torch.zeros(count,device='cuda')
    for _ in range(128):
        action=policy.actor(env.observation()).tanh();action[:,0]=0.
        _,r,i=env.step(action);reward+=r;length+=i['active'];progress+=i['progress']
        assert torch.allclose(env.v,torch.full_like(env.v,speed))
    return [dict(episode=i,course=int(env.course[i]),body_speed=speed,progress=float(progress[i]),failure=float(reward[i,2]),
        active_steps=int(length[i]),mean_forward_speed=float(progress[i]/(.1*length[i].clamp_min(1)))) for i in range(count)]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=HERE/'gate')
    p.add_argument('--output',type=Path,default=HERE/'analysis');a=p.parse_args()
    checked=verify(a.input);run=json.loads((a.input/'run.json').read_text());config=run['config']
    training_checks=[]
    for condition in run['conditions']:
        m=condition['method'];seed=condition['seed']
        with gzip.open(a.input/f'data/training-{m}-seed{seed}.csv.gz','rt') as f:
            import csv
            rows=list(csv.DictReader(f))
        assert len(rows)==config['updates']*config['environments']
        assert sum(int(float(r['length'])) for r in rows)==condition['executed_steps']
        for step in range(1,config['updates']+1):
            chosen=[r for r in rows if int(r['step'])==step]
            assert {int(r['episode']) for r in chosen}==set(range(config['environments']))
        diag=read(a.input/f'data/diagnostics-{m}-seed{seed}.csv')
        assert len(diag)==config['updates']
        assert all(np.isfinite(float(r[k])) for r in diag for k in ['kl','clip_fraction','gradient_norm'])
        assert int(diag[-1]['executed_steps'])==condition['executed_steps']
        initial=np.load(a.input/f'checkpoints/{m}-seed{seed}-step0.npz')
        final=np.load(a.input/condition['last_checkpoint'])
        actor_delta=sum(float(np.square(final[k]-initial[k]).sum()) for k in initial.files if k.startswith('actor.'))
        assert actor_delta>0
        training_checks.append(dict(seed=seed,method=m,rows=len(rows),executed_steps=condition['executed_steps'],actor_change_l2=actor_delta**.5))
    if a.output.exists():raise FileExistsError('Use a fresh analysis output')
    (a.output/'data').mkdir(parents=True);(a.output/'figures').mkdir()
    torch.set_num_threads(1);probes=[];actions=[]
    for condition in run['conditions']:
        m=condition['method'];seed=condition['seed']
        saved=sorted((a.input/'checkpoints').glob(f'{m}-seed{seed}-step*.npz'))
        for path in saved:
            step=int(path.stem.rsplit('step',1)[1]);archive=np.load(path)
            policy=Policy().to('cuda:0');policy.load_state_dict({k:torch.as_tensor(archive[k],device='cuda') for k in archive.files})
            for speed in [0.,1.,3.,6.]:
                nominal=RiskyCorridor(5,'cuda:0',0);nominal.reset(randomize=False);nominal.v.fill_(speed)
                with torch.no_grad():action=policy.actor(nominal.observation()).tanh().cpu().numpy();std=policy.log_std.clamp(-3,1).exp().cpu().numpy()
                assert np.isfinite(action).all() and np.isfinite(std).all()
                for course in range(5):actions.append(dict(seed=seed,method=m,step=step,course=course,body_speed=speed,
                    acceleration=float(action[course,0])*3,turn_rate=float(action[course,1])*1.2,
                    latent_acceleration_std=float(std[0]),latent_turn_std=float(std[1])))
        for step in [0,config['updates']]:
            path=a.input/f'checkpoints/{m}-seed{seed}-step{step}.npz';archive=np.load(path)
            policy=Policy().to('cuda:0');policy.load_state_dict({k:torch.as_tensor(archive[k],device='cuda') for k in archive.files})
            for speed in [1.,2.,3.,4.5]:
                for r in steering_probe(policy,config['evaluation_environments'],seed+40000,speed):
                    probes.append(dict(seed=seed,method=m,step=step,**r))
    csv_write(a.output/'data/steering_probes.csv',probes)
    assert all(np.isfinite(r[k]) for r in probes for k in ['progress','failure','mean_forward_speed'])
    csv_write(a.output/'data/nominal_actions.csv',actions)
    evaluation=read(a.input/'data/evaluation.csv');summary=[]
    for method in config['methods']:
        for step in [0,config['updates']]:
            for mode in ['deterministic','stochastic']:
                for course in range(5):
                    seed_means=[]
                    for seed in config['seeds']:
                        values=[r for r in evaluation if r['method']==method and int(r['step'])==step and r['mode']==mode and int(r['seed'])==seed and int(float(r['course']))==course]
                        seed_means.append([np.mean([float(r[k]) for r in values]) for k in ['progress','failure','speed','stationary','deviation']])
                    vals=np.array(seed_means)
                    summary.append(dict(method=method,step=step,mode=mode,course=course,seeds=len(seed_means),
                        **{k+'_mean':float(vals[:,i].mean()) for i,k in enumerate(['progress','failure','speed','stationary','deviation'])}))
    csv_write(a.output/'data/evaluation_summary.csv',summary)
    probe_summary=[]
    for method in config['methods']:
        for step in [0,config['updates']]:
            for speed in [1.,2.,3.,4.5]:
                for course in range(5):
                    selected=[r for r in probes if r['method']==method and r['step']==step and r['body_speed']==speed and r['course']==course]
                    probe_summary.append(dict(method=method,step=step,body_speed=speed,course=course,
                        episodes=len(selected),failure_rate=float(np.mean([r['failure'] for r in selected])),
                        mean_forward_speed=float(np.mean([r['mean_forward_speed'] for r in selected]))))
    csv_write(a.output/'data/steering_summary.csv',probe_summary)
    # Observational support is recorded separately from interventional skill tests.
    support=[]
    for method in config['methods']:
        for course in range(5):
            for low,high in [(0.,.5),(.5,1.5),(1.5,3.),(3.,6.01)]:
                chosen=[r for r in evaluation if r['method']==method and int(r['step'])==config['updates'] and r['mode']=='stochastic' and int(float(r['course']))==course and low<=float(r['speed'])<high]
                support.append(dict(method=method,course=course,speed_low=low,speed_high=high,episodes=len(chosen),
                    failure_rate=float(np.mean([float(r['failure']) for r in chosen])) if chosen else None))
    csv_write(a.output/'data/observational_speed_support.csv',support)
    original=json.loads((a.input/'gate.json').read_text());four=original['main_comparison_authorized_by_gates']
    comparable=all(r['episodes']==len(config['seeds'])*config['evaluation_environments']//5 for r in probe_summary)
    gates=dict(four_task_gates_passed=four,matched_speed_steering_evaluable=comparable,
        all_five_gates_passed=bool(four and comparable),main_comparison_may_start=bool(four and comparable),
        seed_checks=original['seed_checks'],
        skill_probe_intervention='Hold body speed via zero acceleration from prescribed initial velocity; use learned steering only. This is not the unmodified execution policy or a guarantee of equal forward speed.',
        observational_support_incomplete=any(r['episodes']<20 for r in support),
        no_main_comparison_run_by_this_analysis=True)
    write(a.output/'data/gates.json',gates)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for method in config['methods']:
        curves=[]
        for seed in config['seeds']:
            with gzip.open(a.input/f'data/training-{method}-seed{seed}.csv.gz','rt') as f:
                import csv
                rows=list(csv.DictReader(f))
            curves.append(np.array([[np.mean([float(r[k]) for r in rows if int(r['step'])==step]) for k in ['progress','failure','stationary']] for step in range(1,config['updates']+1)]))
        vals=np.array(curves)
        for j,ax in enumerate(axes):
            mean=vals[:,:,j].mean(0);sd=vals[:,:,j].std(0)
            x=np.arange(1,len(mean)+1)*128*config['environments'];ax.plot(x,mean,label=method);ax.fill_between(x,mean-sd,mean+sd,alpha=.15)
            ax.set_title(['progress','failure fraction','stationary fraction'][j]);ax.set_xlabel('allocated training steps');ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(a.output/'figures/learning.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in config['methods']:
        for step in [0,config['updates']]:
            for ax,speed in zip(axes,[3.,4.5]):
                chosen=[r for r in probe_summary if r['method']==method and r['step']==step and r['body_speed']==speed]
                ax.plot([r['course'] for r in chosen],[r['failure_rate'] for r in chosen],'-o',label=f'{method}@{step}')
                ax.set_title(f'fixed body speed {speed}, learned steering only');ax.set_xlabel('course0 straight;1/2 gentle;3/4 sharp');ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(a.output/'figures/steering.png',dpi=140);plt.close(fig)
    write(a.output/'data/validation.json',dict(**checked,analysis_inputs={str(p.relative_to(ROOT)).replace('\\','/') if p.is_relative_to(ROOT) else str(p):digest(p) for p in [Path(__file__),a.input/'manifest.json']},
        exact_common_body_speeds_verified=True,matched_probe_episodes=len(probes),training_integrity=training_checks))
    write(a.output/'manifest.json',dict(complete=True,sha256={str(p.relative_to(a.output)).replace('\\','/'):digest(p) for p in a.output.rglob('*') if p.is_file()}))
    print(json.dumps(gates))


if __name__=='__main__':main()
