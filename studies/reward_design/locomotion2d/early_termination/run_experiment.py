"""Grouped reward and conditional termination diagnostics; frozen baseline PPO."""
import argparse,json,time,random,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as prior
from .learner import collector
from .audit import HERE,ROOT
from studies.reward_design.locomotion2d.flat_ground.run_experiment import sha,inputs as baseline_inputs


def inputs():
    values=baseline_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_locomotion_reward_audit.py']:values[p.relative_to(ROOT).as_posix()]=sha(p)
    return values


def train(cfg,method,seed,out,cost=0.):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    policy=prior.Policy(30,8).cuda();optimizer=torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    stream=collector(policy,cfg,seed,method,cost);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();diagnostics=[];audits=[]
    def save(step):
        torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                        config=cfg,method=method,seed=seed,updates=step,executed_steps=stream.steps,resume_supported=False,diagnostic_cost=cost),out/f'step{step}.pt')
    def audit(step,n):
        for noise in [0.,1.]:audits.append(dict(update=step,noise=noise,**prior.evaluate(policy,cfg,30000000+seed,n,noise)))
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),environments=len(stream.envs),
                                                  physics_execution='sequential CPU Box2D, batched CUDA inference',weights=stream.envs[0].robot.reward_weights)))
    save(0);audit(0,cfg['evaluation_episodes'])
    try:
        for step in range(1,cfg['updates']+1):
            data,info=stream.collect('composite');t=time.perf_counter();stats=prior.update(policy,optimizer,data,cfg)
            policy.observe(data['raw_obs']);diagnostics.append(dict(update=step,total_steps=stream.steps,update_seconds=time.perf_counter()-t,**info,**stats))
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:
                save(step);audit(step,cfg['final_evaluation_episodes'] if step==cfg['updates'] else cfg['evaluation_episodes'])
            (out/'progress.json').write_text(json.dumps(dict(update=step,updates=cfg['updates'],executed_steps=stream.steps,seconds=time.perf_counter()-started,last_update=diagnostics[-1])))
    finally:stream.close()
    result=dict(config=cfg,method=method,seed=seed,diagnostic_cost=cost,seconds=time.perf_counter()-started,actual_device='cuda:0',executed_steps=stream.steps,
                audit_steps=sum(a['executed_steps'] for a in audits),diagnostics=diagnostics,evaluations=audits,training_episodes=stream.episodes)
    (out/'result.json').write_text(json.dumps(result,indent=2));(out/'inputs.json').write_text(json.dumps(inputs(),indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--seed',required=True,type=int);p.add_argument('--cost',type=float,default=0.);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    r=train(cfg,a.method,a.seed,a.output,a.cost);print(json.dumps(dict(method=a.method,seed=a.seed,updates=cfg['updates'],seconds=r['seconds'])))
