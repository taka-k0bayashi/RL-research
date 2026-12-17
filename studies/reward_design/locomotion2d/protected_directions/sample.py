"""Private CUDA evaluation on paired panels; no training RNG or RMS changes."""
import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features
from studies.reward_design.locomotion2d.robust_efficiency.settings import CASES


@torch.no_grad()
def sample(policy,cfg,panel,case,out,episodes=16):
    assert str(next(policy.parameters()).device)=='cuda:0'
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    amplitude,strength,seconds=CASES[case];gen=torch.Generator(device='cuda').manual_seed(panel+50000000)
    epsilon=torch.randn((episodes,500,8),device='cuda',generator=gen)
    envs=[AmplitudeA2(base.options(cfg),amplitude) for _ in range(episodes)]
    obs=np.stack([e.reset(panel+i) for i,e in enumerate(envs)]);active=np.ones(episodes,dtype=bool)
    arrays=[dict(features=[],ends=[],action=[],raw_obs=[]) for e in envs];impulses=[]
    try:
        for step in range(500):
            ids=np.flatnonzero(active)
            if not len(ids):break
            if strength and step==round(seconds*50):
                for i in ids:
                    e=envs[i];bodies=[b for b in e._world.world.bodies if b.type==2]
                    mass=sum(b.mass for b in bodies);before=sum(b.mass*b.linearVelocity.x for b in bodies)
                    e._base.ApplyLinearImpulse((mass*strength,0.),e._base.worldCenter,True)
                    after=sum(b.mass*b.linearVelocity.x for b in bodies);assert abs(after-before-mass*strength)<2e-4
                    impulses.append(dict(episode=int(i),mass=mass,strength=strength,momentum_change=after-before))
                    obs[i]=e._observation()
            dist=policy.distribution(policy.normalize(torch.as_tensor(obs[ids],device='cuda')))
            actions=dist.loc+dist.scale*epsilon[torch.as_tensor(ids,device='cuda'),step]
            assert torch.isfinite(actions).all()
            for i,action in zip(ids,actions.cpu().numpy()):
                arrays[i]['raw_obs'].append(obs[i].copy())
                obs[i],_,term,trunc,info=envs[i].step_detailed(action)
                a=arrays[i];a['features'].append(original_features(info));a['ends'].append([term,trunc]);a['action'].append(action.copy())
                if term or trunc:active[i]=False
    finally:
        for e in envs:e.close()
    rows=[];traces={}
    for ep,a in enumerate(arrays):
        data={k:np.asarray(v) for k,v in a.items()};f=data['features'];assert np.isfinite(f).all()
        fall=bool(data['ends'][-1,0]);rmse=float(np.sqrt(f[:,10].mean()))
        mask=(f[:,6]>=.75)&(f[:,6]<1.25)&(abs(f[:,7])<=.5)
        rows.append(dict(episode=ep,length=len(f),fall=fall,success=bool(not fall and len(f)==500 and f[-1,8]>=5 and rmse<=.5),
            goal_fraction=float(f[:,9].sum()/10),distance=float(f[-1,8]),body_rmse=rmse,
            work=float(f[:,1].sum()),torque_square=float(f[:,0].sum()),matched_steps=int(mask.sum()),
            matched_work=float(f[mask,1].sum()),matched_torque_square=float(f[mask,0].sum())))
        path=out/f'episode{ep}.npz';np.savez_compressed(path,**data);traces[path.name]=sha(path)
    result=dict(case=case,panel=panel,episodes=episodes,rows=rows,traces=traces,impulses=impulses,
        physical_steps=sum(r['length'] for r in rows),seconds=time.perf_counter()-started,actual_device='cuda:0',
        allocated_bytes=torch.cuda.memory_allocated(),terrain_sha256=[e.terrain_sha256 for e in envs],
        goal_fraction=float(np.mean([r['goal_fraction'] for r in rows])),fall=float(np.mean([r['fall'] for r in rows])),
        success=float(np.mean([r['success'] for r in rows])))
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
