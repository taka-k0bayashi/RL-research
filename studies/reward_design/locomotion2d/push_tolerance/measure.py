"""Frozen A2 impulse-strength curves with a shared exact pre-impulse history."""
import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.action_noise.measure import checkpoint_source
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha

STRENGTHS=[-.9,-.6,-.3,-.15,0.,.15,.3,.6,.9]
TIMES=[4.5,5.5]


def endpoint(f,ends,push_step):
    fall=bool(ends[-1,0]);nonfall=bool(len(f)==500 and not fall);post=f[push_step:]
    found=None
    if len(f)>push_step:
        velocity=np.convolve(f[:,6],np.ones(10)/10,mode='valid')
        for end in range(push_step+59,min(push_step+151,len(f)+1)):
            if np.all(abs(velocity[end-59:end-9]-1.)<=.2):found=end*.02-push_step*.02;break
    rmse=float(np.sqrt(f[:,10].mean()))
    return dict(length=len(f),fall=fall,nonfall=nonfall,success=bool(nonfall and f[-1,8]>=5 and rmse<=.5),
        survival_seconds=len(f)*.02,distance=float(f[-1,8]),body_rmse=rmse,
        post_world_rmse=float(np.sqrt(post[:,11].mean())) if len(post) else None,
        post_pitch_mean=float(post[:,7].mean()) if len(post) else None,
        post_pitch_std=float(post[:,7].std()) if len(post) else None,
        speed_return=bool(found is not None and nonfall),return_seconds=found if found is not None and nonfall else None,
        work=float(f[:,1].sum()),torque_square=float(f[:,0].sum()))


@torch.no_grad()
def run(method,seed,actor,out,episodes=4):
    if not torch.cuda.is_available():raise RuntimeError('CUDA inference required')
    assert actor in ['deterministic','learned'];torch.set_num_threads(1);started=time.perf_counter()
    checkpoint,reference=checkpoint_source(method,seed);saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(saved['config'],command=1.,episode_seconds=10.)
    policy=base.Policy(30,8).cuda();policy.load_state_dict(saved['policy']);policy.eval()
    gen=torch.Generator(device='cuda').manual_seed(reference['epsilon_seed'])
    epsilon=torch.randn((32,500,8),device='cuda',generator=gen)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),episodes=episodes,
        actor=actor,checkpoint_sha256=sha(checkpoint),training=False),indent=2))
    traces={};rows=[];impulses=[];physics=0;inference_calls=0;action_proof=None

    def feedback(obs,ids,episode_ids,step):
        nonlocal inference_calls,action_proof
        dist=policy.distribution(policy.normalize(torch.as_tensor(obs[ids],device='cuda')))
        noise=epsilon[torch.as_tensor(episode_ids,device='cuda'),step]
        scale=dist.scale if actor=='learned' else torch.zeros_like(dist.scale)
        actions=dist.loc+scale*noise;assert torch.isfinite(actions).all();inference_calls+=1
        if action_proof is None:
            action_proof=dict(mean=dist.loc[0].cpu().tolist(),scale=scale[0].cpu().tolist(),
                epsilon=noise[0].cpu().tolist(),action=actions[0].cpu().tolist())
        return dict(zip(ids,actions.cpu().numpy()))

    # Generate the shared baseline under this actor, then replay its actions to
    # the branch point. This avoids kernel/batch-shape differences in prefixes.
    envs=[AmplitudeA2(base.options(cfg),0.) for _ in range(episodes)]
    obs=np.stack([e.reset(reference['reset_seed']+i) for i,e in enumerate(envs)])
    active=np.ones(episodes,dtype=bool);acc=[dict(features=[],ends=[],action=[]) for e in envs]
    try:
        for step in range(500):
            ids=np.flatnonzero(active)
            if not len(ids):break
            actions=feedback(obs,ids,ids,step)
            for i in ids:
                obs[i],_,term,trunc,info=envs[i].step_detailed(actions[i]);a=acc[i]
                a['features'].append(original_features(info));a['ends'].append([term,trunc]);a['action'].append(actions[i].copy());physics+=1
                if term or trunc:active[i]=False
    finally:
        for e in envs:e.close()
    baseline=[{k:np.asarray(v) for k,v in a.items()} for a in acc]
    for ep,data in enumerate(baseline):
        path=out/f'baseline-ep{ep}.npz';np.savez_compressed(path,**data);traces[path.name]=sha(path)
    for seconds in TIMES:
        push_step=round(seconds*50)
        contexts=[(strength,ep) for strength in STRENGTHS for ep in range(episodes)]
        envs=[AmplitudeA2(base.options(cfg),0.) for _ in contexts]
        obs=np.stack([e.reset(reference['reset_seed']+ep) for e,(_,ep) in zip(envs,contexts)])
        active=np.ones(len(envs),dtype=bool);applied=[False]*len(envs);contacts=[None]*len(envs)
        acc=[dict(features=[],ends=[],action=[]) for e in envs]
        try:
            for step in range(500):
                ids=np.flatnonzero(active)
                if not len(ids):break
                if step==push_step:
                    for i in ids:
                        e=envs[i];strength,ep=contexts[i]
                        contact=e._contacts()[0];contacts[i]=sum(int(c)<<j for j,c in enumerate(contact))
                        bodies=[b for b in e._world.world.bodies if b.type==2];mass=sum(b.mass for b in bodies)
                        before=sum(b.mass*b.linearVelocity.x for b in bodies);impulse=mass*strength
                        e._base.ApplyLinearImpulse((impulse,0.),e._base.worldCenter,True)
                        after=sum(b.mass*b.linearVelocity.x for b in bodies);assert abs(after-before-impulse)<2e-4
                        impulses.append(dict(strength=strength,episode=ep,push_seconds=seconds,mass=mass,
                            impulse=impulse,momentum_change=after-before,COM_delta_velocity=(after-before)/mass,
                            contact_mask=contacts[i],pre_pitch=float(e._base.angle)))
                        applied[i]=bool(strength!=0);obs[i]=e._observation()
                if step>=push_step:
                    actions=feedback(obs,ids,[contexts[i][1] for i in ids],step)
                else:actions={i:baseline[contexts[i][1]]['action'][step] for i in ids}
                for i in ids:
                    obs[i],_,term,trunc,info=envs[i].step_detailed(actions[i]);f=original_features(info)
                    if step<push_step:
                        old=baseline[contexts[i][1]]
                        np.testing.assert_array_equal(f,old['features'][step]);np.testing.assert_array_equal([term,trunc],old['ends'][step])
                    a=acc[i];a['features'].append(f);a['ends'].append([term,trunc]);a['action'].append(actions[i].copy());physics+=1
                    if term or trunc:active[i]=False
        finally:
            for e in envs:e.close()
        for i,(strength,ep) in enumerate(contexts):
            data={k:np.asarray(v) for k,v in acc[i].items()};assert all(np.isfinite(v).all() for v in data.values())
            path=out/f't{seconds}-a{strength}-ep{ep}.npz';np.savez_compressed(path,**data);traces[path.name]=sha(path)
            rows.append(dict(method=method,seed=seed,actor=actor,episode=ep,strength=strength,push_seconds=seconds,
                push_applied=applied[i],contact_mask=contacts[i],trace=path.name,reused_baseline=False,
                **endpoint(data['features'],data['ends'],push_step)))
    result=dict(method=method,seed=seed,actor=actor,episodes=episodes,rows=rows,traces=traces,impulses=impulses,
        physical_steps=physics,unique_episodes=len(traces),prefix_generation_steps=sum(len(d['features']) for d in baseline),training_steps=0,actual_device='cuda:0',
        inference_calls=inference_calls,action_proof=action_proof,max_replay_error=0.,
        reset_seed=reference['reset_seed'],epsilon_seed=reference['epsilon_seed'],epsilon_draw_shape=[32,500,8],
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
