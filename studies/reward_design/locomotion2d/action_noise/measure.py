"""Frozen-policy audits with learned, zero, or common H0 action noise."""
import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.terrain_robustness.measure import source


def checkpoint_source(method,seed):
    _,reference=source('H0',seed)
    if method in ['K0','K1']:
        folder=ROOT/'runs/locomotion2d-purpose-controls/main/audits'/f'{method}-seed{seed}-cm3'
        meta=json.loads((folder/'result.json').read_text())
    else:
        _,meta=source(method,seed)
    checkpoint=ROOT/meta['checkpoint']
    assert sha(checkpoint)==meta['checkpoint_sha256']
    return checkpoint,reference

@torch.no_grad()
def audit(method,seed,mode,out,episodes=16):
    checkpoint,reference=checkpoint_source(method,seed)
    cm=3
    assert mode in ['learned','deterministic','common']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA inference required')
    torch.set_num_threads(1);started=time.perf_counter()
    checkpoint,out=Path(checkpoint).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(saved['config'],command=1.,episode_seconds=10.)
    policy=base.Policy(30,8).cuda();policy.load_state_dict(saved['policy']);policy.eval()
    anchor,_=checkpoint_source('H0',seed)
    common_std=torch.load(anchor,map_location='cpu',weights_only=True)['policy']['log_std'].cuda().clamp(-3,1).exp()
    generator=torch.Generator(device='cuda').manual_seed(reference['epsilon_seed'])
    epsilon=torch.randn((32,500,8),generator=generator,device='cuda')
    envs=[AmplitudeA2(base.options(cfg),cm/100) for _ in range(episodes)]
    obs=np.stack([env.reset(reference['reset_seed']+i) for i,env in enumerate(envs)])
    terrain_hashes=[env.terrain_sha256 for env in envs]
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),
        environments=episodes,amplitude_cm=cm,mode=mode,common_std=common_std.cpu().tolist(),terrain_sha256=terrain_hashes),indent=2))
    active=np.ones(episodes,dtype=bool);acc=[dict(features=[],ends=[],action=[]) for env in envs]
    action_proof=None
    try:
        for step in range(500):
            ids=np.flatnonzero(active)
            if not len(ids):
                break
            dist=policy.distribution(policy.normalize(torch.as_tensor(obs[ids],device='cuda')))
            noise=epsilon[torch.as_tensor(ids,device='cuda'),step]
            scale=dist.scale if mode=='learned' else (common_std if mode=='common' else torch.zeros_like(common_std))
            actions=dist.loc+scale*noise
            assert torch.isfinite(actions).all()
            if action_proof is None:
                action_proof=dict(mean=dist.loc[0].cpu().tolist(),scale=(dist.scale[0] if mode=='learned' else scale).cpu().tolist(),epsilon=noise[0].cpu().tolist(),action=actions[0].cpu().tolist())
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
    result=dict(action_proof=action_proof,method=method,seed=seed,mode=mode,common_std=common_std.cpu().tolist(),amplitude_cm=cm,episodes=episodes,rows=rows,traces=traces,
        actual_device='cuda:0',seconds=time.perf_counter()-started,physical_steps=sum(r['length'] for r in rows),
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),
        reset_seed=reference['reset_seed'],epsilon_seed=reference['epsilon_seed'],epsilon_draw_shape=[32,500,8],terrain_sha256=terrain_hashes)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
