"""PPO training entry point for a separately accounted terrain/work comparison."""
import argparse,json,random,time,hashlib,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.performance_protection.learner import load,snapshot
from studies.reward_design.locomotion2d.gait_diagnostics.run_diagnostics import entry
from .learner import Collector

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibrate():
    from rl_lab.envs.robots2d import make_a2
    weights=make_a2().reward_weights;rows=[]
    for seed in range(100,110):
        e=entry('H0',seed);folder=ROOT/e['folder']
        with np.load(folder/'traces.npz') as data:
            x=data['features']
            a3=-weights['torques']*x[:,2]-weights['dof_acc']*x[:,3]-weights['action_rate']*x[:,4]
            rows.append(dict(seed=seed,steps=len(x),a3_sum=float(a3.sum()),work_sum=float(x[:,1].sum()),source_trace_sha256=sha(folder/'traces.npz')))
    # One coefficient across seeds, matched to the expected penalty at the sources.
    coefficient=.3*sum(r['a3_sum'] for r in rows)/sum(r['work_sum'] for r in rows)
    return dict(a3_coefficient=.3,work_coefficient=float(coefficient),units='absolute mechanical work in J; coefficient reward/J',
                scope='Calibration using existing H0 final-policy128episode audits; no new rollouts; not energy/electrical efficiency equivalence',sources=rows)


def train(method,seed,out,calibration,trial=False,cold=False,updates=128):
    assert method in ['J0','J1','J2','J3']
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    cfg.update(updates=4 if trial else updates,checkpoint_interval=2 if trial else 8)
    if trial:cfg['rollout_steps']=64
    rough=method in ['J2','J3'];cost='work' if method in ['J1','J3'] else 'a3'
    coefficient=calibration['work_coefficient' if cost=='work' else 'a3_coefficient']
    p=base.Policy(30,8).cuda();optimizer=torch.optim.Adam(p.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    collector=Collector(p,cfg,seed+700,rough,cost,coefficient)
    parent=None
    if not cold:
        parent=ROOT/entry('H0',seed)['checkpoint'];load(p,optimizer,torch.load(parent,map_location='cpu',weights_only=True))
    out=Path(out);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();diagnostics=[]
    startup=dict(actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),environments=len(collector.envs),
                 source=str(parent.relative_to(ROOT)) if parent else None,source_sha256=sha(parent) if parent else None,
                 cold=cold,rough=rough,cost=cost,coefficient=coefficient,optimizer_states=len(optimizer.state),
                 exact_physics_resume=False,terrain_sha256=[e.terrain_sha256 for e in collector.envs],
                 ground_shape_types=[type(f.shape).__name__ for b in collector.envs[0]._world.world.bodies if b.type==0 for f in b.fixtures],
                 max_height=float(np.max(abs(collector.envs[0].terrain_vertices[:,1]+.01))))
    (out/'startup.json').write_text(json.dumps(startup,indent=2))
    def save(step):
        torch.save(dict(**snapshot(p,optimizer),config=cfg,method=method,seed=seed,updates=step,
                        controls=dict(rough=rough,cost=cost,coefficient=coefficient),resume_supported=False),out/f'step{step}.pt')
    save(0)
    try:
        for update in range(1,cfg['updates']+1):
            data,info=collector.collect('composite');stats=base.update(p,optimizer,data,cfg);p.observe(data['raw_obs'])
            assert stats['actor_delta_norm']>0 and np.isfinite(stats['actor_delta_norm'])
            diagnostics.append(dict(update=update,**info,**stats))
            if update%cfg['checkpoint_interval']==0 or update==cfg['updates']:save(update)
            (out/'progress.json').write_text(json.dumps(dict(update=update,updates=cfg['updates'],seconds=time.perf_counter()-start)))
    finally:collector.close()
    result=dict(method=method,seed=seed,cold=cold,trial=trial,config=cfg,actual_device='cuda:0',
                executed_steps=collector.steps,seconds=time.perf_counter()-start,diagnostics=diagnostics,
                startup=startup,training_episodes=collector.episodes,calibration=calibration)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--method',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--trial',action='store_true');parser.add_argument('--cold',action='store_true')
    parser.add_argument('--updates',type=int,default=128);parser.add_argument('--calibration',type=Path,required=True);a=parser.parse_args()
    r=train(a.method,a.seed,a.output,json.loads(a.calibration.read_text()),a.trial,a.cold,a.updates)
    print(json.dumps({k:r[k] for k in ['method','seed','cold','executed_steps','seconds']}))
