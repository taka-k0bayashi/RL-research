"""All rewards on identical recorded traces, with survival-independent noise."""
import json,time,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms.locomotion_ppo import Policy,options
from rl_lab.envs import make_environment
from .learner import GROUPS,transform

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def specs():
    return [dict(seed=s,label=label,source=source,step=step,noise=noise) for s in [0,1,2]
            for label,source,step in [('initial','composite',0),('composite64','composite',64),('composite256','composite',256),('goal128','goal_only',128),('goal256','goal_only',256)]
            for noise in [0.,1.]]


def checkpoint(spec):return ROOT/f"runs/locomotion2d-flat-ground/{spec['source']}-seed{spec['seed']}/step{spec['step']}.pt"
def key(spec):return f"{spec['label']}-seed{spec['seed']}-noise{spec['noise']:g}"


@torch.no_grad()
def run(spec,out,episodes=64):
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA inference required')
    torch.set_num_threads(1);started=time.perf_counter();saved=torch.load(checkpoint(spec),map_location='cpu',weights_only=True);cfg=saved['config']
    envs=[make_environment('a2_2d',options(cfg)) for _ in range(min(16,episodes))]
    p=Policy(30,8).cuda();p.load_state_dict(saved['policy']);p.eval()
    conf=tomllib.loads((HERE/'config.toml').read_text());horizon=round(cfg['episode_seconds']/.02)
    generator=torch.Generator(device='cuda').manual_seed(conf['audit_seed']+spec['seed'])
    epsilon=torch.randn((episodes,horizon,8),device='cuda',generator=generator)
    names=sorted(envs[0].robot.reward_weights);weights=np.array([envs[0].robot.reward_weights[k] for k in names]);data={k:[] for k in ['episode','step','raw','weighted','action','physical','ends']}
    try:
        for start in range(0,episodes,len(envs)):
            batch=envs[:min(len(envs),episodes-start)];obs=np.stack([e.reset(conf['audit_reset_seed']+spec['seed']*1000+start+i) for i,e in enumerate(batch)])
            active=np.ones(len(batch),dtype=bool);t=0
            while active.any():
                ids=np.flatnonzero(active);dist=p.distribution(p.normalize(torch.as_tensor(obs[ids],device='cuda')))
                actions=dist.loc+spec['noise']*dist.scale*epsilon[start+torch.as_tensor(ids,device='cuda'),t]
                for i,action in zip(ids,actions.cpu().numpy()):
                    e=batch[i];new,reward,term,trunc,info=e.step_detailed(action);obs[i]=new
                    raw=np.array([info['raw_reward_terms'][k] for k in names]);weighted=np.array([info['weighted_reward_terms'][k] for k in names])
                    np.testing.assert_allclose(weighted,raw*weights*e.control_dt,rtol=1e-12,atol=1e-12)
                    assert abs(weighted.sum()-reward)<1e-9
                    for k,value in dict(episode=start+i,step=t,raw=raw,weighted=weighted,action=action,
                        physical=[e._base.position[0],e._base.linearVelocity[0],info['forward_velocity'],e._base.angle],ends=[term,trunc]).items():data[k].append(value)
                    if term or trunc:active[i]=False
                t+=1
    finally:
        for e in envs:e.close()
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    arrays={k:np.asarray(v) for k,v in data.items()};np.savez_compressed(out/'traces.npz',**arrays)
    from studies.reward_design.locomotion2d.flat_ground.run_experiment import sha
    meta=dict(spec=spec,episodes=episodes,term_names=names,weights=weights.tolist(),dt=.02,horizon=horizon,gamma=cfg['gamma'],seconds=time.perf_counter()-started,
              actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),executed_steps=len(arrays['step']),
              checkpoint=str(checkpoint(spec).relative_to(ROOT)),checkpoint_sha256=sha(checkpoint(spec)),reset_seed=conf['audit_reset_seed']+spec['seed']*1000,
              epsilon_seed=conf['audit_seed']+spec['seed'],trace_sha256=sha(out/'traces.npz'))
    (out/'audit.json').write_text(json.dumps(meta,indent=2));return meta


def summarize(folder):
    meta=json.loads((folder/'audit.json').read_text())
    with np.load(folder/'traces.npz') as archive:v={k:archive[k] for k in archive.files}
    names=meta['term_names'];goal=names.index('tracking_lin_vel');gamma=meta['gamma'];dt=meta['dt']
    rows=[];terms=[];profiles=[]
    for ep in range(meta['episodes']):
        ids=np.flatnonzero(v['episode']==ep);order=ids[np.argsort(v['step'][ids])];steps=v['step'][order];assert np.array_equal(steps,np.arange(len(steps)))
        weighted=v['weighted'][order];discount=gamma**steps;total=weighted.sum(1);duration=len(steps)*dt
        row=dict(**{k:meta['spec'][k] for k in ['label','seed','noise']},episode=ep,length=len(steps),survival_seconds=duration,
                 terminated=bool(v['ends'][order[-1],0]),goal_return=float(weighted[:,goal].sum()),composite_return=float(total.sum()),
                 goal_discounted=float(discount@weighted[:,goal]),composite_discounted=float(discount@total),
                 composite_survival_rate=float(total.sum()/duration),composite_scheduled_rate=float(total.sum()/(meta['horizon']*dt)),
                 discounted_survived_mass=float(discount.sum()),distance=float(v['physical'][order[-1],0]),
                 mean_world_velocity=float(v['physical'][order,1].mean()),mean_body_velocity=float(v['physical'][order,2].mean()))
        for group,keep in GROUPS.items():row[f'{group}_return']=float(weighted[:,[names.index(k) for k in keep]].sum())
        rows.append(row)
        for j,name in enumerate(names):terms.append(dict(**{k:row[k] for k in ['label','seed','noise','episode']},term=name,raw_integral=float(v['raw'][order,j].sum()*dt),weighted_return=float(weighted[:,j].sum()),discounted_return=float(discount@weighted[:,j])))
    for start in range(0,meta['horizon'],25):
        mask=(v['step']>=start)&(v['step']<start+25);count=int(mask.sum());survived=sum(r['length']>start for r in rows)
        profiles.append(dict(**{k:meta['spec'][k] for k in ['label','seed','noise']},time_seconds=start*dt,survival_probability=survived/meta['episodes'],active_steps=count,
                             conditional_reward_per_step=float(v['weighted'][mask].sum()/count) if count else 0.,
                             mean_reward_over_all_episodes=float(v['weighted'][mask].sum()/(25*meta['episodes']))))
    return rows,terms,profiles
