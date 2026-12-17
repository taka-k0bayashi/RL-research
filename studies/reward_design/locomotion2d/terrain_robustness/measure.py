"""Independent difficulty audits and exact saved-action motor diagnostics."""
import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms.locomotion_ppo import Policy,options
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from .environment import AmplitudeA2,JointA2

SOURCE=ROOT/'runs/locomotion2d-terrain-energy/main/audits'
HERE=Path(__file__).resolve().parent
METHODS=['H0','J0','J1','J2','J3']


def source(method,seed,terrain='flat'):
    folder=SOURCE/f'{method}-seed{seed}-{terrain}'
    return folder,json.loads((folder/'result.json').read_text())


@torch.no_grad()
def audit(method,seed,amplitude,out,episodes=16):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA policy inference required')
    torch.set_num_threads(1)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();_,meta=source(method,seed)
    checkpoint=ROOT/meta['checkpoint'];assert sha(checkpoint)==meta['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(saved['config'],command=1.,episode_seconds=10.)
    policy=Policy(30,8).cuda();policy.load_state_dict(saved['policy']);policy.eval()
    generator=torch.Generator(device='cuda').manual_seed(meta['epsilon_seed'])
    # Preserve the original32-episode CUDA draw shape, not just its seed.
    epsilon=torch.randn((meta['episodes'],500,8),device='cuda',generator=generator)
    envs=[AmplitudeA2(options(cfg),amplitude) for _ in range(episodes)]
    obs=np.stack([env.reset(meta['reset_seed']+i) for i,env in enumerate(envs)])
    terrain_hashes=[env.terrain_sha256 for env in envs]
    shape_types=[type(f.shape).__name__ for body in envs[0]._world.world.bodies if body.type==0 for f in body.fixtures]
    max_height=float(np.max(abs(envs[0].terrain_vertices[:,1]+.01)))
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),environments=episodes,
        amplitude=amplitude,shape_types=shape_types,max_height=max_height),indent=2))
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
                new,_,term,trunc,info=envs[i].step_detailed(action);obs[i]=new
                acc[i]['features'].append(original_features(info));acc[i]['ends'].append([term,trunc]);acc[i]['action'].append(action.copy())
                if term or trunc:
                    active[i]=False
    finally:
        for env in envs:
            env.close()
    rows=[];traces={}
    for episode,data in enumerate(acc):
        data={k:np.asarray(v) for k,v in data.items()};f=data['features'];fall=bool(data['ends'][-1,0])
        rmse=float(np.sqrt(f[:,10].mean()))
        row=dict(method=method,seed=seed,amplitude=amplitude,episode=episode,length=len(f),fall=fall,
            success=bool(not fall and len(f)==500 and f[-1,8]>=5 and rmse<=.5),survival_seconds=len(f)*.02,
            distance=float(f[-1,8]),body_rmse=rmse,world_rmse=float(np.sqrt(f[:,11].mean())),
            torque_square=float(f[:,0].sum()),work=float(f[:,1].sum()),goal_fraction=float(f[:,9].sum()/10))
        rows.append(row);path=out/f'episode{episode}.npz';np.savez_compressed(path,**data);traces[path.name]=sha(path)
    result=dict(method=method,seed=seed,amplitude=amplitude,episodes=episodes,rows=rows,traces=traces,
        physical_steps=sum(r['length'] for r in rows),seconds=time.perf_counter()-start,actual_device='cuda:0',
        checkpoint=meta['checkpoint'],checkpoint_sha256=meta['checkpoint_sha256'],reset_seed=meta['reset_seed'],
        epsilon_seed=meta['epsilon_seed'],epsilon_draw_shape=list(epsilon.shape),terrain_sha256=terrain_hashes)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


def replay(method,seed,out,episodes=16):
    start=time.perf_counter();folder,meta=source(method,seed)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    env=JointA2(dict(command_range=[1.,1.],episode_seconds=10.,initial_joint_noise=.05))
    rows=[];traces={};max_error=0.;work_error=0.;square_error=0.
    try:
        for episode in range(episodes):
            env.reset(meta['reset_seed']+episode);joint=[];features=[]
            with np.load(folder/f'episode{episode}.npz') as old:
                for step,action in enumerate(old['action']):
                    _,_,term,trunc,info=env.step_detailed(action);f=original_features(info)
                    max_error=max(max_error,float(np.max(abs(f-old['features'][step]))))
                    np.testing.assert_array_equal(f,old['features'][step])
                    assert np.array_equal([term,trunc],old['ends'][step])
                    sample=np.asarray(env.joint_samples)
                    work=float(np.sum(abs(sample[:,0]*sample[:,1])+abs(sample[:,0]*sample[:,2]))*.5*.005)
                    square=float(np.sum(sample[:,0]**2)*.005)
                    work_error=max(work_error,abs(work-info['mechanical_abs_work']))
                    square_error=max(square_error,abs(square-info['motor_torque_square']))
                    np.testing.assert_allclose([work,square],[info['mechanical_abs_work'],info['motor_torque_square']],rtol=1e-12,atol=1e-9)
                    joint.append(sample);features.append(f)
            data=np.asarray(joint);f=np.asarray(features)
            path=out/f'episode{episode}.npz'
            np.savez_compressed(path,joints=data,features=f,effort=env._effort)
            traces[path.name]=sha(path)
            rows.append(dict(episode=episode,length=len(f)))
    finally:
        env.close()
    result=dict(method=method,seed=seed,episodes=episodes,rows=rows,traces=traces,
        physical_steps=sum(r['length'] for r in rows),seconds=time.perf_counter()-start,
        execution='CPU Box2D saved-action replay; no new NN inference or training',
        joint_names=list(env.joint_names),effort_limits=env._effort.tolist(),
        max_replay_error=max_error,max_work_identity_error=work_error,max_torque_identity_error=square_error,
        source_result_sha256=sha(folder/'result.json'),source_traces=meta['traces'])
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
