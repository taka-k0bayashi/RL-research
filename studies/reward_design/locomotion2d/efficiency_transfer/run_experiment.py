import argparse,json,random,time,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as prior
from .learner import collector,restore,weights
from studies.reward_design.locomotion2d.early_termination.run_experiment import inputs as inherited_inputs
from studies.reward_design.locomotion2d.flat_ground.run_experiment import sha

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def source(seed):return ROOT/f'runs/locomotion2d-flat-ground/goal_only-seed{seed}/step256.pt'


def inputs():
    values=inherited_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_locomotion_efficiency.py']:values[p.relative_to(ROOT).as_posix()]=sha(p)
    return values


def configured(method):
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    if method.startswith('D'):cfg.update(updates=128,checkpoint_interval=32)
    return cfg


def train(method,seed,out,trial=False):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    cfg=configured(method)
    if trial:cfg.update(updates=4,rollout_steps=64,episode_seconds=1.,checkpoint_interval=4,evaluation_episodes=2,final_evaluation_episodes=2)
    policy=prior.Policy(30,8).cuda();optimizer=torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    stream=collector(policy,cfg,seed,method);late=method.startswith('D')
    if late:restore(policy,optimizer,source(seed))
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();diagnostics=[];audits=[]
    def save(step):
        torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),config=cfg,
                        method=method,seed=seed,updates=step,source_updates=256 if late else 0,executed_steps=stream.steps,resume_supported=False),out/f'step{step}.pt')
    def audit(step,n):
        for noise in [0.,1.]:audits.append(dict(update=step,noise=noise,**prior.evaluate(policy,cfg,30000000+seed,n,noise)))
    startup=dict(actual_device=str(next(policy.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),environments=len(stream.envs),weights=weights(method),
                 optimizer_state_count=len(optimizer.state),source=str(source(seed).relative_to(ROOT)) if late else None,source_sha256=sha(source(seed)) if late else None,
                 environment_reset_seed=seed+(100 if late else 0),normalizer_reinitialized=False if late else True,exact_physics_resume=False)
    (out/'startup.json').write_text(json.dumps(startup,indent=2));save(0);audit(0,cfg['evaluation_episodes'])
    try:
        for step in range(1,cfg['updates']+1):
            data,info=stream.collect('composite');t=time.perf_counter();stats=prior.update(policy,optimizer,data,cfg);policy.observe(data['raw_obs'])
            diagnostics.append(dict(update=step,total_steps=stream.steps,update_seconds=time.perf_counter()-t,**info,**stats))
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:
                save(step);audit(step,cfg['final_evaluation_episodes'] if step==cfg['updates'] else cfg['evaluation_episodes'])
            (out/'progress.json').write_text(json.dumps(dict(update=step,updates=cfg['updates'],executed_steps=stream.steps,seconds=time.perf_counter()-started,last_update=diagnostics[-1])))
    finally:stream.close()
    r=dict(config=cfg,method=method,seed=seed,seconds=time.perf_counter()-started,actual_device='cuda:0',executed_steps=stream.steps,audit_steps=sum(a['executed_steps'] for a in audits),
           diagnostics=diagnostics,evaluations=audits,training_episodes=stream.episodes,shared_prefix_steps=524288 if late else 0)
    (out/'result.json').write_text(json.dumps(r,indent=2));(out/'inputs.json').write_text(json.dumps(inputs(),indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2));return r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--trial',action='store_true');a=p.parse_args()
    r=train(a.method,a.seed,a.output,a.trial);print(json.dumps(dict(method=a.method,seed=a.seed,updates=r['config']['updates'],seconds=r['seconds'])))
