"""No training: audit-action replays followed by paired closed-loop push recovery."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms.locomotion_ppo import Policy
from .measure import GaitA2,original_features,gait_metrics

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
RAW=ROOT/'runs/locomotion2d-gait-diagnostics'
PAIRS=ROOT/'runs/locomotion2d-adaptive-rejection/audit_map.json'
BRANCHES=['baseline','push_forward','push_backward']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def entry(method,seed):
    return next(r for r in json.loads(PAIRS.read_text()) if r['method']==method and r['seed']==seed and r['endpoint']=='final')


def recovery(reference,perturbed):
    if len(reference)!=500:return dict(recovery_assessable=False,recovered=None,recovery_seconds=None)
    if len(perturbed)<=250:return dict(recovery_assessable=False,recovered=None,recovery_seconds=None)
    # Operational return to paired trajectory:1s sustained small smoothed errors,
    # ending by8s, plus survival to10s. This is not a Floquet-stability estimate.
    n=min(len(reference),len(perturbed));dv=perturbed[:n,6]-reference[:n,6];da=perturbed[:n,7]-reference[:n,7]
    smooth=lambda x:np.convolve(x,np.ones(10)/10,mode='valid')
    speed,pitch=smooth(dv),smooth(da);found=None
    for end in range(300,min(401,n+1)):
        # Valid convolution element j ends at original index j+9.
        a,b=end-50-9,end-9
        if a>=250 and np.all(abs(speed[a:b])<=.2) and np.all(abs(pitch[a:b])<=.1):
            found=end*.02-5.;break
    return dict(recovery_assessable=True,recovered=bool(found is not None and n==500),recovery_seconds=found if found is not None and n==500 else None)


@torch.no_grad()
def run(method,seed,out,episodes=16,branches=BRANCHES):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA inference required; no CPU fallback')
    start=time.perf_counter();e=entry(method,seed);folder=ROOT/e['folder'];meta=json.loads((folder/'audit.json').read_text())
    checkpoint=ROOT/e['checkpoint'];assert sha(checkpoint)==e['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);policy=Policy(30,8).cuda();policy.load_state_dict(saved['policy']);policy.eval()
    generator=torch.Generator(device='cuda').manual_seed(meta['epsilon_seed'])
    epsilon=torch.randn((128,500,8),device='cuda',generator=generator)
    with np.load(folder/'traces.npz') as data:
        source=[]
        for ep in range(episodes):
            ids=np.flatnonzero(data['episode']==ep);ids=ids[np.argsort(data['step'][ids])]
            source.append({k:data[k][ids] for k in ['action','features','ends']})
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[];feet=[];physical_steps=0;max_error=0.;inference_calls=0;traces={}
    (out/'startup.json').write_text(json.dumps(dict(actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),environments=episodes,training=False,checkpoint_sha256=sha(checkpoint)),indent=2))
    for branch in branches:
        envs=[GaitA2() for _ in range(episodes)]
        observations=np.stack([env.reset(meta['reset_seed']+ep) for ep,env in enumerate(envs)])
        active=np.ones(episodes,dtype=bool);acc=[{k:[] for k in ['features','ends','action','contacts','body','normal','tangent','slip','footx']} for _ in envs]
        applied=[False]*episodes
        try:
            for step in range(500):
                ids=np.flatnonzero(active)
                if not len(ids):break
                actions={}
                if branch!='baseline' and step>=250:
                    # Apply impulse BEFORE obtaining feedback observation at t=5s.
                    if step==250:
                        sign=1. if branch=='push_forward' else -1.
                        for i in ids:
                            env=envs[i];env._base.ApplyLinearImpulse((sign*env.total_mass*.3,0.),env._base.worldCenter,True)
                            observations[i]=env._observation();applied[i]=True
                    distribution=policy.distribution(policy.normalize(torch.as_tensor(observations[ids],device='cuda')))
                    assert torch.isfinite(distribution.loc).all()
                    act=distribution.loc+distribution.scale*epsilon[torch.as_tensor(ids,device='cuda'),step]
                    actions=dict(zip(ids,act.cpu().numpy()));inference_calls+=1
                else:
                    for i in ids:
                        assert step<len(source[i]['action'])
                        actions[i]=source[i]['action'][step]
                for i in ids:
                    env=envs[i];obs,_,term,trunc,info=env.step_detailed(actions[i]);observations[i]=obs
                    features=original_features(info)
                    if branch=='baseline' or step<250:
                        error=float(np.max(abs(features-source[i]['features'][step])));max_error=max(max_error,error)
                        np.testing.assert_allclose(features,source[i]['features'][step],rtol=1e-7,atol=1e-7)
                        assert np.array_equal([term,trunc],source[i]['ends'][step])
                    a=acc[i];a['features'].append(features);a['ends'].append([term,trunc]);a['action'].append(np.array(actions[i],copy=True))
                    for key in ['contacts','body','normal','tangent','slip','footx']:a[key].append([sample[key] for sample in env.gait_samples])
                    physical_steps+=1
                    if term or trunc:active[i]=False
        finally:
            for env in envs:env.close()
        for ep,data in enumerate(acc):
            data={k:np.asarray(v) for k,v in data.items()};f=data['features'];name=f'{branch}-ep{ep}.npz'
            np.savez_compressed(out/name,**data);traces[name]=sha(out/name)
            metric,foot_rows=gait_metrics(data);context=dict(method=method,seed=seed,episode=ep,branch=branch)
            fell=bool(data['ends'][-1,0]);success=not fell and f[-1,8]>=5 and np.sqrt(f[:,10].mean())<=.5
            result=dict(**context,steps=len(f),fall=fell,success=bool(success),distance=float(f[-1,8]),work=float(f[:,1].sum()),
                        torque_square=float(f[:,0].sum()),push_applied=applied[ep],**metric)
            if branch!='baseline':
                reference=np.load(out/f'baseline-ep{ep}.npz')['features']
                result.update(recovery(reference,f))
                if fell:result.update(recovered=False,recovery_seconds=None)
            else:result.update(recovery_assessable=False,recovered=None,recovery_seconds=None)
            rows.append(result);feet.extend(dict(**context,**r) for r in foot_rows)
        print(f'{method} seed{seed}: {branch} finished',flush=True)
        (out/'progress.json').write_text(json.dumps(dict(branch=branch,seconds=time.perf_counter()-start,
            physical_steps=physical_steps,inference_calls=inference_calls)))
    record=dict(method=method,seed=seed,episodes=episodes,branches=list(branches),actual_device=str(next(policy.parameters()).device),
                allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),parallelism=1,
                checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),source_audit=str(folder.relative_to(ROOT)),
                source_trace_sha256=sha(folder/'traces.npz'),max_replay_error=max_error,physical_steps=physical_steps,inference_calls=inference_calls,
                seconds=time.perf_counter()-start,rows=rows,feet=feet,traces=traces,impulse_com_delta_velocity=.3,push_seconds=5.)
    (out/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--seed',required=True,type=int)
    p.add_argument('--episodes',type=int,default=16);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.method,a.seed,a.output,a.episodes);print(json.dumps({k:r[k] for k in ['seconds','physical_steps','max_replay_error','inference_calls']}))
