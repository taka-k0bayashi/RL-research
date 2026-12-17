"""Independent closed-loop audits on actual flat and rough collision terrain."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from rl_lab.algorithms.locomotion_ppo import Policy, options
from studies.reward_design.locomotion2d.gait_diagnostics.measure import (
    GaitMeter, Impulses, gait_metrics, original_features,
)
from .environment import CostTerrainA2
from .run_experiment import ROOT, sha


class AuditA2(CostTerrainA2):
    def __init__(self, cfg, rough):
        super().__init__(options(cfg), rough=rough)
        world = self._world.world
        assert world.contactListener is None
        self.listener = Impulses()
        world.contactListener = self.listener
        self._world = GaitMeter(world, self)
        self.gait_samples = []

    def step_detailed(self, action):
        self.gait_samples = []
        result = super().step_detailed(action)
        assert len(self.gait_samples) == 4
        return result


@torch.no_grad()
def audit(checkpoint, method, seed, rough, out, episodes=32):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA inference required; no CPU fallback')
    torch.set_num_threads(1)
    start_time = time.perf_counter()
    checkpoint, out = Path(checkpoint).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = dict(saved['config'], command=1., episode_seconds=10.)
    policy = Policy(30, 8).cuda()
    policy.load_state_dict(saved['policy'])
    policy.eval()
    generator = torch.Generator(device='cuda').manual_seed(197400000 + seed)
    epsilon = torch.randn((episodes, 500, 8), generator=generator, device='cuda')
    reset_seed = 197300000 + seed * 1000
    envs = [AuditA2(cfg, rough) for _ in range(min(16, episodes))]
    rows, bins, terrain_hashes, trace_hashes = [], [], [], {}
    physical_steps = 0
    (out/'startup.json').write_text(json.dumps(dict(
        actual_device=str(next(policy.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(), rough=rough,
        environments=len(envs), checkpoint_sha256=sha(checkpoint)), indent=2))
    try:
        for first in range(0, episodes, len(envs)):
            batch = envs[:min(len(envs), episodes-first)]
            obs = np.stack([env.reset(reset_seed+first+i) for i,env in enumerate(batch)])
            terrain_hashes.extend(env.terrain_sha256 for env in batch)
            active = np.ones(len(batch), dtype=bool)
            accum = [{k: [] for k in ['features','ends','action','contacts','body','normal','tangent','slip','footx']} for env in batch]
            for step in range(500):
                ids = np.flatnonzero(active)
                if not len(ids):
                    break
                distribution = policy.distribution(policy.normalize(torch.as_tensor(obs[ids], device='cuda')))
                actions = distribution.loc + distribution.scale * epsilon[first+torch.as_tensor(ids,device='cuda'),step]
                assert torch.isfinite(actions).all()
                for i, action in zip(ids, actions.cpu().numpy()):
                    env = batch[i]
                    new, _, term, trunc, info = env.step_detailed(action)
                    obs[i] = new
                    data = accum[i]
                    data['features'].append(original_features(info))
                    data['ends'].append([term,trunc])
                    data['action'].append(action.copy())
                    for key in ['contacts','body','normal','tangent','slip','footx']:
                        data[key].append([sample[key] for sample in env.gait_samples])
                    physical_steps += 1
                    if term or trunc:
                        active[i] = False
            for i, values in enumerate(accum):
                data = {k: np.asarray(v) for k,v in values.items()}
                episode = first+i
                target = out/f'episode{episode}.npz'
                np.savez_compressed(target, **data)
                trace_hashes[target.name] = sha(target)
                features = data['features']
                assert np.isfinite(features).all() and len(features) <= 500
                fall = bool(data['ends'][-1,0])
                rmse = float(np.sqrt(features[:,10].mean()))
                gait, feet = gait_metrics(data)
                rows.append(dict(method=method,seed=seed,terrain='rough' if rough else 'flat',episode=episode,
                    length=len(features),fall=fall,success=bool(not fall and len(features)==500 and features[-1,8]>=5. and rmse<=.5),
                    survival_seconds=len(features)*.02,distance=float(features[-1,8]),body_rmse=rmse,
                    world_rmse=float(np.sqrt(features[:,11].mean())),goal_fraction=float(features[:,9].sum()/10),
                    torque_square=float(features[:,0].sum()),work=float(features[:,1].sum()),
                    feet=feet,**gait))
                # Common speed/pitch conditions; retain support counts for overlap checks.
                for b,(lo,hi) in enumerate([(0.75,1.),(1.,1.25)]):
                    mask=(features[:,6]>=lo)&(features[:,6]<hi)&(abs(features[:,7])<=.5)
                    bins.append(dict(episode=episode,bin=b,steps=int(mask.sum()),
                        torque_square_sum=float(features[mask,0].sum()),work_sum=float(features[mask,1].sum())))
            (out/'progress.json').write_text(json.dumps(dict(episodes_done=len(rows),physical_steps=physical_steps,
                seconds=time.perf_counter()-start_time)))
    finally:
        for env in envs:
            env.close()
    result = dict(method=method,seed=seed,terrain='rough' if rough else 'flat',episodes=episodes,
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),
        reset_seed=reset_seed,epsilon_seed=197400000+seed,terrain_sha256=terrain_hashes,
        actual_device=str(next(policy.parameters()).device),device_name=torch.cuda.get_device_name(0),
        allocated_bytes=torch.cuda.memory_allocated(),physical_steps=physical_steps,
        seconds=time.perf_counter()-start_time,rows=rows,bins=bins,traces=trace_hashes)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
