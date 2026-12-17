"""Frozen-policy paired impulse evaluation with exact saved-action prefixes."""
import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.action_noise.measure import checkpoint_source
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.terrain_robustness.measure import source
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features,FEET

BRANCHES=['baseline','push_forward','push_backward']


def baseline_source(method,seed):
    if method in ['K0','K1']:
        folder=ROOT/'runs/locomotion2d-purpose-controls/main/audits'/f'{method}-seed{seed}-cm0'
        return folder,json.loads((folder/'result.json').read_text())
    return source(method,seed)


def partial_state(env):
    body=env._base
    return np.array([body.position.y,body.linearVelocity.x,body.linearVelocity.y,body.angle,
        *[env.sole_position(name)[0]-body.position.x for name in FEET]],dtype=float)


def target_return(features,fall):
    """1s sustained smoothed command tracking, ending by8s; survive to10s."""
    if len(features)<=250:return dict(target_assessable=False,target_recovered=None,target_seconds=None)
    smooth=lambda a:np.convolve(a,np.ones(10)/10,mode='valid')
    speed=smooth(features[:,6]);pitch=smooth(features[:,7]);found=None
    for end in range(309,min(401,len(features)+1)):
        a,b=end-50-9,end-9
        if np.all(abs(speed[a:b]-1.)<=.2) and np.all(abs(pitch[a:b])<=.2):
            found=end*.02-5.;break
    recovered=bool(found is not None and len(features)==500 and not fall)
    return dict(target_assessable=True,target_recovered=recovered,target_seconds=found if recovered else None)


def endpoint(features,ends):
    f=features;fall=bool(ends[-1,0]);rmse=float(np.sqrt(f[:,10].mean()))
    post=f[250:];post_rmse=float(np.sqrt(post[:,11].mean())) if len(post) else None
    return dict(length=len(f),fall=fall,success=bool(not fall and len(f)==500 and f[-1,8]>=5 and rmse<=.5),
        survival_seconds=len(f)*.02,distance=float(f[-1,8]),body_rmse=rmse,world_rmse=float(np.sqrt(f[:,11].mean())),
        post_world_rmse=post_rmse,work=float(f[:,1].sum()),torque_square=float(f[:,0].sum()),
        **target_return(f,fall))


@torch.no_grad()
def run(method,seed,out,episodes=16):
    if not torch.cuda.is_available():raise RuntimeError('CUDA inference required')
    torch.set_num_threads(1);started=time.perf_counter()
    checkpoint,reference=checkpoint_source(method,seed);folder,meta=baseline_source(method,seed)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(saved['config'],command=1.,episode_seconds=10.)
    policy=base.Policy(30,8).cuda();policy.load_state_dict(saved['policy']);policy.eval()
    gen=torch.Generator(device='cuda').manual_seed(reference['epsilon_seed'])
    epsilon=torch.randn((32,500,8),device='cuda',generator=gen)
    source_data=[];source_hashes={}
    for ep in range(episodes):
        path=folder/f'episode{ep}.npz';assert sha(path)==meta['traces'][path.name]
        with np.load(path) as data:source_data.append({k:data[k].copy() for k in ['features','action','ends']})
        source_hashes[str(path.relative_to(ROOT))]=sha(path)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),episodes=episodes,
        checkpoint_sha256=sha(checkpoint),training=False),indent=2))
    rows=[];traces={};impulses=[];steps=0;inference_calls=0;baseline_steps=0
    for branch in BRANCHES:
        envs=[AmplitudeA2(base.options(cfg),0.) for _ in range(episodes)]
        obs=np.stack([e.reset(reference['reset_seed']+i) for i,e in enumerate(envs)])
        active=np.ones(episodes,dtype=bool);applied=[False]*episodes
        acc=[dict(features=[],action=[],ends=[],state=[]) for e in envs]
        try:
            for step in range(500):
                ids=np.flatnonzero(active)
                if not len(ids):break
                if branch!='baseline' and step>=250:
                    if step==250:
                        sign=1. if branch=='push_forward' else -1.
                        for i in ids:
                            e=envs[i];bodies=[b for b in e._world.world.bodies if b.type==2]
                            mass=sum(b.mass for b in bodies);before=sum(b.mass*b.linearVelocity.x for b in bodies)
                            impulse=sign*mass*.3
                            e._base.ApplyLinearImpulse((impulse,0.),e._base.worldCenter,True)
                            after=sum(b.mass*b.linearVelocity.x for b in bodies)
                            assert abs(after-before-impulse)<1e-4
                            obs[i]=e._observation();applied[i]=True
                            impulses.append(dict(branch=branch,episode=int(i),step=step,mass=mass,
                                impulse=impulse,momentum_change=after-before,COM_delta_velocity=(after-before)/mass))
                    dist=policy.distribution(policy.normalize(torch.as_tensor(obs[ids],device='cuda')))
                    actions=dict(zip(ids,(dist.loc+dist.scale*epsilon[torch.as_tensor(ids,device='cuda'),step]).cpu().numpy()))
                    inference_calls+=1
                else:
                    actions={i:source_data[i]['action'][step] for i in ids}
                for i in ids:
                    obs[i],_,term,trunc,info=envs[i].step_detailed(actions[i]);f=original_features(info)
                    if branch=='baseline' or step<250:
                        np.testing.assert_array_equal(f,source_data[i]['features'][step])
                        np.testing.assert_array_equal([term,trunc],source_data[i]['ends'][step])
                    a=acc[i];a['features'].append(f);a['action'].append(actions[i].copy());a['ends'].append([term,trunc]);a['state'].append(partial_state(envs[i]))
                    steps+=1;baseline_steps+=int(branch=='baseline')
                    if term or trunc:active[i]=False
        finally:
            for e in envs:e.close()
        for ep,data in enumerate(acc):
            arrays={k:np.asarray(v) for k,v in data.items()};assert all(np.isfinite(v).all() for v in arrays.values())
            path=out/f'{branch}-ep{ep}.npz';np.savez_compressed(path,**arrays);traces[path.name]=sha(path)
            rows.append(dict(method=method,seed=seed,branch=branch,episode=ep,push_applied=applied[ep],**endpoint(arrays['features'],arrays['ends'])))
    result=dict(method=method,seed=seed,episodes=episodes,rows=rows,traces=traces,impulses=impulses,
        physical_steps=steps,baseline_replay_steps=baseline_steps,push_steps=steps-baseline_steps,
        actual_device=str(next(policy.parameters()).device),inference_calls=inference_calls,
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),source_traces=source_hashes,
        reset_seed=reference['reset_seed'],epsilon_seed=reference['epsilon_seed'],epsilon_draw_shape=[32,500,8],
        max_replay_error=0.,seconds=time.perf_counter()-started,training_steps=0)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
