import json,time,tomllib
from pathlib import Path
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.protection_ablation.run_experiment import train as acquire,qualify
from studies.reward_design.locomotion2d.adaptive_rejection.run_experiment import train as continue_goal
from studies.reward_design.locomotion2d.performance_protection.learner import snapshot,load
from studies.reward_design.locomotion2d.protected_directions.learner import full_equal
from studies.reward_design.locomotion2d.robust_efficiency.evaluate import evaluate
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha

STAGES=[384,512,640]


def create(seed,source_root):
    torch.set_num_threads(1);torch.manual_seed(seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    meta=json.loads((Path(source_root)/'result.json').read_text());assert meta['qualified'] and meta['seed']==seed
    parent=ROOT/meta['checkpoint'];assert sha(parent)==meta['checkpoint_sha256']
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    p=base.Policy(30,8).cuda();opt=torch.optim.Adam(p.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    load(p,opt,torch.load(parent,map_location='cpu',weights_only=True));return p,opt,cfg,parent,meta


def build(seed,out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    parent=None;previous=0;attempts=[];costs=[];qualification=None
    for stage in STAGES:
        folder=out/f'S{stage}'
        result=acquire(f'S{stage}',seed,folder,updates=stage-previous,parent=parent)
        parent=folder/f'step{stage-previous}.pt';qfile=out/f'qualification{stage}.json'
        q=qualify(parent,seed,qfile);qualification=qfile
        attempts.append(q);costs.append(dict(stage=stage,training_steps=result['executed_steps'],
            monitor_steps=result['monitor_steps'],qualification_steps=q['evaluation']['executed_steps']))
        previous=stage
        if q['eligible']:break
    if not attempts[-1]['eligible']:
        (out/'failure.json').write_text(json.dumps(dict(seed=seed,reason='acquisition_cap640_failed',attempts=attempts,costs=costs),indent=2))
        raise RuntimeError(f'Acquisition failed seed{seed}; no replacement or silent exclusion')
    h0=out/'H0';continued=continue_goal('H0',seed,h0,updates=128,qualification=qualification)
    parent=h0/'step128.pt';saved=torch.load(parent,weights_only=True,map_location='cpu')
    p=base.Policy(30,8).cuda();opt=torch.optim.Adam(p.parameters(),lr=saved['config']['learning_rate'],eps=1e-5)
    load(p,opt,saved);before=snapshot(p,opt)
    admission=evaluate(p,saved['config'],1210000000+seed*100000,'flat',out/'admission',32)
    assert full_equal(before,snapshot(p,opt))
    qualified=admission['success']>=.8 and admission['fall']<=.2
    total=sum(c['training_steps']+c['monitor_steps']+c['qualification_steps'] for c in costs)+continued['executed_steps']+continued['monitor_steps']+admission['physical_steps']
    result=dict(seed=seed,qualified=qualified,checkpoint=str(parent.relative_to(ROOT)),checkpoint_sha256=sha(parent),
        attempts=attempts,source_costs=costs,H0_training_steps=continued['executed_steps'],H0_monitor_steps=continued['monitor_steps'],
        admission=admission,source_total_physical_steps=total,actual_device='cuda:0',seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    if not qualified:raise RuntimeError(f'H0 admission failed seed{seed}; preserve and stop, do not replace')
    return result
