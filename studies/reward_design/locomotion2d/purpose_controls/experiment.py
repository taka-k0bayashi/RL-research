"""Purpose-only continuation controls with the exact J source/reset/PPO settings."""
import json,random,time,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.terrain_energy.learner import Collector
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha,entry
from studies.reward_design.locomotion2d.performance_protection.learner import load,snapshot
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.terrain_robustness.measure import source


def train(method,seed,out,updates=128):
    assert method in ['K0','K1']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    cfg.update(updates=updates,checkpoint_interval=8)
    policy=base.Policy(30,8).cuda();optimizer=torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    rough=method=='K1'
    collector=Collector(policy,cfg,seed+700,rough,'a3',0.)
    parent=ROOT/entry('H0',seed)['checkpoint']
    load(policy,optimizer,torch.load(parent,map_location='cpu',weights_only=True))
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    startup=dict(actual_device=str(next(policy.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),
        source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),rough=rough,
        coefficient=0.,training_reward='speed_tracking_only',environments=len(collector.envs),
        collector_seed=seed+700,terrain_sha256=[env.terrain_sha256 for env in collector.envs],
        optimizer_states=len(optimizer.state),exact_physics_resume=False)
    (out/'startup.json').write_text(json.dumps(startup,indent=2))
    def save(update):
        torch.save(dict(**snapshot(policy,optimizer),config=cfg,method=method,seed=seed,updates=update,
            controls=dict(rough=rough,reward='goal_only',coefficient=0.),resume_supported=False),out/f'step{update}.pt')
    save(0);started=time.perf_counter();diagnostics=[]
    try:
        for update in range(1,updates+1):
            data,info=collector.collect('composite')
            stats=base.update(policy,optimizer,data,cfg);policy.observe(data['raw_obs'])
            assert stats['actor_delta_norm']>0 and np.isfinite(stats['actor_delta_norm'])
            diagnostics.append(dict(update=update,**info,**stats))
            if update%8==0 or update==updates:
                save(update)
            (out/'progress.json').write_text(json.dumps(dict(update=update,updates=updates,seconds=time.perf_counter()-started)))
    finally:
        collector.close()
    result=dict(method=method,seed=seed,config=cfg,actual_device='cuda:0',executed_steps=collector.steps,
        seconds=time.perf_counter()-started,diagnostics=diagnostics,training_episodes=collector.episodes,startup=startup)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


@torch.no_grad()
def audit(checkpoint,method,seed,cm,out,episodes=16):
    assert method in ['K0','K1'] and cm in [0,1,2,3,5]
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA inference required')
    torch.set_num_threads(1);started=time.perf_counter()
    checkpoint,out=Path(checkpoint).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    _,reference=source('H0',seed)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(saved['config'],command=1.,episode_seconds=10.)
    policy=base.Policy(30,8).cuda();policy.load_state_dict(saved['policy']);policy.eval()
    generator=torch.Generator(device='cuda').manual_seed(reference['epsilon_seed'])
    epsilon=torch.randn((32,500,8),generator=generator,device='cuda')
    envs=[AmplitudeA2(base.options(cfg),cm/100) for _ in range(episodes)]
    obs=np.stack([env.reset(reference['reset_seed']+i) for i,env in enumerate(envs)])
    terrain_hashes=[env.terrain_sha256 for env in envs]
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),
        environments=episodes,amplitude_cm=cm,terrain_sha256=terrain_hashes),indent=2))
    active=np.ones(episodes,dtype=bool);acc=[dict(features=[],ends=[],action=[]) for env in envs]
    try:
        for step in range(500):
            ids=np.flatnonzero(active)
            if not len(ids):
                break
            dist=policy.distribution(policy.normalize(torch.as_tensor(obs[ids],device='cuda')))
            actions=dist.loc+dist.scale*epsilon[torch.as_tensor(ids,device='cuda'),step]
            assert torch.isfinite(actions).all()
            for i,action in zip(ids,actions.cpu().numpy()):
                obs[i],_,term,trunc,info=envs[i].step_detailed(action)
                acc[i]['features'].append(original_features(info));acc[i]['ends'].append([term,trunc]);acc[i]['action'].append(action.copy())
                if term or trunc:
                    active[i]=False
    finally:
        for env in envs:env.close()
    rows=[];traces={}
    for episode,data in enumerate(acc):
        data={key:np.asarray(value) for key,value in data.items()};f=data['features']
        assert np.isfinite(f).all()
        fall=bool(data['ends'][-1,0]);rmse=float(np.sqrt(f[:,10].mean()))
        rows.append(dict(method=method,seed=seed,amplitude_cm=cm,episode=episode,length=len(f),
            success=bool(not fall and len(f)==500 and f[-1,8]>=5 and rmse<=.5),fall=fall,
            survival_seconds=len(f)*.02,distance=float(f[-1,8]),body_rmse=rmse,world_rmse=float(np.sqrt(f[:,11].mean())),
            work=float(f[:,1].sum()),torque_square=float(f[:,0].sum()),goal_fraction=float(f[:,9].sum()/10)))
        path=out/f'episode{episode}.npz';np.savez_compressed(path,**data);traces[path.name]=sha(path)
    result=dict(method=method,seed=seed,amplitude_cm=cm,episodes=episodes,rows=rows,traces=traces,
        actual_device='cuda:0',seconds=time.perf_counter()-started,physical_steps=sum(r['length'] for r in rows),
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),
        reset_seed=reference['reset_seed'],epsilon_seed=reference['epsilon_seed'],epsilon_draw_shape=[32,500,8],terrain_sha256=terrain_hashes)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
