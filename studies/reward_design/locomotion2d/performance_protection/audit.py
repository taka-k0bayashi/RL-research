import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms.locomotion_ppo import Policy,options
from studies.reward_design.locomotion2d.efficiency_transfer.environment import MeasuredA2
from .run_experiment import ROOT,sha

EDGES=[-np.inf,0.,.25,.5,.75,1.,1.25,1.5,2.,np.inf]
FEATURES=['motor_torque_square','mechanical_abs_work','reward_torque_square','dof_acc_integral','action_rate_integral',
          'body_velocity','world_velocity','pitch','distance','goal','body_squared_error','world_squared_error']


def specs():
    return [dict(method=m,seed=s,noise=n) for m in [*[f'E{i}' for i in range(6)],*[f'F{i}' for i in range(6)],'R'] for s in [0,1,2] for n in [0.,1.]]


def key(spec):return f"{spec['method']}-seed{spec['seed']}-noise{spec['noise']:g}"


def checkpoint(raw,spec):
    m=spec['method'];s=spec['seed'];old=ROOT/'runs/locomotion2d-efficiency/paths'
    if m=='R':return old/f'D0-seed{s}/step128.pt'
    if m in ['E0','E1']:return old/f"{'D0' if m=='E0' else 'D3'}-seed{s}/step128.pt"
    return raw/'paths'/f'{m}-seed{s}'/f"step{384 if m=='E5' else 128}.pt"


@torch.no_grad()
def run(raw,spec,out,episodes=64,checkpoint_override=None):
    if not torch.cuda.is_available():raise RuntimeError('CUDA inference required')
    torch.set_num_threads(1);started=time.perf_counter();file=checkpoint_override or checkpoint(raw,spec);saved=torch.load(file,weights_only=True,map_location='cpu')
    cfg=dict(saved['config'],episode_seconds=10.,command=1.);p=Policy(30,8).cuda();p.load_state_dict(saved['policy']);p.eval()
    envs=[MeasuredA2(options(cfg)) for _ in range(min(16,episodes))];generator=torch.Generator(device='cuda').manual_seed(106000000+spec['seed'])
    epsilon=torch.randn((episodes,500,8),device='cuda',generator=generator);data={k:[] for k in ['episode','step','action','features','substeps','ends']}
    try:
        for start in range(0,episodes,len(envs)):
            batch=envs[:min(len(envs),episodes-start)];obs=np.stack([e.reset(105000000+spec['seed']*1000+start+i) for i,e in enumerate(batch)])
            active=np.ones(len(batch),dtype=bool);t=0
            while active.any():
                ids=np.flatnonzero(active);dist=p.distribution(p.normalize(torch.as_tensor(obs[ids],device='cuda')))
                actions=dist.loc+spec['noise']*dist.scale*epsilon[start+torch.as_tensor(ids,device='cuda'),t]
                for i,action in zip(ids,actions.cpu().numpy()):
                    env=batch[i];new,_,term,trunc,info=env.step_detailed(action);obs[i]=new;raw_terms=info['raw_reward_terms']
                    features=[info['motor_torque_square'],info['mechanical_abs_work'],raw_terms['torques']*.02,raw_terms['dof_acc']*.02,raw_terms['action_rate']*.02,
                              info['forward_velocity'],info['world_velocity'],info['pitch'],info['position'],raw_terms['tracking_lin_vel']*.02,
                              (info['forward_velocity']-1.)**2,(info['world_velocity']-1.)**2]
                    for k,value in dict(episode=start+i,step=t,action=action,features=features,substeps=info['substep_energy'],ends=[term,trunc]).items():data[k].append(value)
                    if term or trunc:active[i]=False
                t+=1
    finally:
        for e in envs:e.close()
    out=Path(out);out.mkdir(parents=True,exist_ok=False);np.savez_compressed(out/'traces.npz',**{k:np.asarray(v) for k,v in data.items()})
    meta=dict(spec=spec,episodes=episodes,feature_names=FEATURES,dt=.02,sim_dt=.005,checkpoint=str(file.relative_to(ROOT)),checkpoint_sha256=sha(file),
              actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),seconds=time.perf_counter()-started,
              executed_steps=len(data['step']),trace_sha256=sha(out/'traces.npz'),reset_seed=105000000+spec['seed']*1000,epsilon_seed=106000000+spec['seed'])
    (out/'audit.json').write_text(json.dumps(meta,indent=2));return meta


def summarize(folder):
    meta=json.loads((folder/'audit.json').read_text())
    with np.load(folder/'traces.npz') as f:v={k:f[k] for k in f.files}
    rows=[];bins=[];x=v['features'];meta_fields={k:meta['spec'][k] for k in ['method','seed','noise']}
    for ep in range(meta['episodes']):
        ids=np.flatnonzero(v['episode']==ep);ids=ids[np.argsort(v['step'][ids])];a=x[ids];duration=len(ids)*.02
        rmse=float(np.sqrt(a[:,10].mean()));fall=bool(v['ends'][ids[-1],0])
        rows.append(dict(**meta_fields,episode=ep,length=len(ids),survival_seconds=duration,fall=fall,success=not fall and a[-1,8]>=5. and rmse<=.5,
                         distance=float(a[-1,8]),body_rmse=rmse,world_rmse=float(np.sqrt(a[:,11].mean())),goal_return=float(a[:,9].sum()),goal_fraction=float(a[:,9].sum()/10),
                         motor_torque_square=float(a[:,0].sum()),mechanical_abs_work=float(a[:,1].sum()),reward_torque_square=float(a[:,2].sum()),
                         dof_acc_integral=float(a[:,3].sum()),action_rate_integral=float(a[:,4].sum()),mean_motor_torque_square=float(a[:,0].sum()/duration),
                         mean_mechanical_power=float(a[:,1].sum()/duration)))
    idx=np.searchsorted(EDGES,x[:,6],side='right')-1
    for upright in [False,True]:
        for b in range(9):
            mask=(idx==b)&((abs(x[:,7])<=.5) if upright else True);n=int(mask.sum())
            bins.append(dict(**meta_fields,upright=upright,bin=b,low=str(EDGES[b]),high=str(EDGES[b+1]),steps=n,seconds=n*.02,
                             torque_square_sum=float(x[mask,0].sum()),work_sum=float(x[mask,1].sum()),
                             mean_torque_square=float(x[mask,0].sum()/(n*.02)) if n else '',mean_power=float(x[mask,1].sum()/(n*.02)) if n else ''))
    return rows,bins
