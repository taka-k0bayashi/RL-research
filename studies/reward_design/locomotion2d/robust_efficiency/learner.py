"""Same flat PPO candidates, with increasingly broad paired performance guards."""
import json,time,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.terrain_energy.learner import Collector
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha,entry
from studies.reward_design.locomotion2d.performance_protection.learner import snapshot,load
from .evaluate import evaluate
from .settings import *


def compare(candidate,reference):
    assert candidate['case']==reference['case'] and candidate['panel']==reference['panel']
    assert candidate['terrain_sha256']==reference['terrain_sha256']
    assert len(candidate['rows'])==len(reference['rows'])
    result={}
    for metric in ['goal_fraction','fall']:
        d=np.array([a[metric]-b[metric] for a,b in zip(candidate['rows'],reference['rows'])],dtype=float)
        se=float(d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else 0.
        result[metric+'_difference']=float(d.mean());result[metric+'_se']=se
    result['passed']=bool(result['goal_fraction_difference']-UNCERTAINTY*result['goal_fraction_se']>=-GOAL_DROP
        and result['fall_difference']+UNCERTAINTY*result['fall_se']<=FALL_INCREASE)
    return result


def create(seed):
    torch.set_num_threads(1);torch.manual_seed(seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA training required')
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    p=base.Policy(30,8).cuda();opt=torch.optim.Adam(p.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    parent=ROOT/entry('H0',seed)['checkpoint'];load(p,opt,torch.load(parent,map_location='cpu',weights_only=True))
    return p,opt,cfg,parent


def prepare(seed,out,blocks=8,episodes=16,qualification_episodes=32):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent=create(seed);before=snapshot(p,opt)
    qualification=evaluate(p,cfg,panel_seed(seed,kind='qualification'),'flat',out/'qualification',qualification_episodes)
    records=[]
    for block in range(1,blocks+1):
        for case in REFERENCE_CASES:
            folder=out/f'block{block}'/case
            r=evaluate(p,cfg,panel_seed(seed,block),case,folder,episodes)
            records.append(dict(block=block,case=case,result=str((folder/'result.json').relative_to(ROOT)),sha256=sha(folder/'result.json'),physical_steps=r['physical_steps']))
    after=snapshot(p,opt)
    for k in before['policy']:assert torch.equal(before['policy'][k],after['policy'][k])
    assert torch.equal(before['torch_rng'],after['torch_rng']) and torch.equal(before['cuda_rng'],after['cuda_rng'])
    result=dict(seed=seed,blocks=blocks,episodes=episodes,source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),
        qualified=bool(qualification['success']>=.8 and qualification['fall']<=.2),
        qualification=qualification,records=records,physical_steps=sum(r['physical_steps'] for r in records)+qualification['physical_steps'],
        actual_device='cuda:0',evaluation_leaves_policy_RNG_unchanged=True,seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result


def train(method,seed,out,references,coefficient,updates=128,block_updates=16,episodes=16):
    assert method in METHODS and updates%block_updates==0
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent=create(seed);cfg.update(updates=updates,checkpoint_interval=block_updates)
    reference_root=Path(references);reference_record=json.loads((reference_root/'result.json').read_text())
    assert reference_record['qualified'],f'Independent source qualification failed for seed{seed}; preserve failure, do not silently drop'
    confidence=1.;training_steps=0;selection_steps=0;reference_charge=0;diagnostics=[];decisions=[];ledger=[];training_episodes=[]
    startup=dict(actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),
        source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),source_qualified=True,coefficient=coefficient,
        blocks=updates//block_updates,block_updates=block_updates,environments=cfg['environments'],exact_physics_resume=False)
    (out/'startup.json').write_text(json.dumps(startup,indent=2))
    def save(update):
        path=out/f'step{update}.pt';torch.save(dict(**snapshot(p,opt),config=cfg,method=method,seed=seed,updates=update,
            confidence=confidence,resume_supported=False),path)
        ledger.append(dict(update=update,checkpoint=str(path.relative_to(ROOT)),sha256=sha(path),training_steps=training_steps,
            selection_steps=selection_steps,reference_charge=reference_charge,total_steps=training_steps+selection_steps+reference_charge))
    save(0)
    for block in range(1,updates//block_updates+1):
        anchor=snapshot(p,opt);q_before=confidence;used=0. if method=='L0' else coefficient*confidence
        reset_seed=seed+700+block*10000
        collector=Collector(p,cfg,reset_seed,False,'work',used);load(p,opt,anchor)
        discarded=0
        try:
            for j in range(block_updates):
                batch,info=collector.collect('composite');stats=base.update(p,opt,batch,cfg);p.observe(batch['raw_obs'])
                assert stats['actor_delta_norm']>0 and np.isfinite(stats['actor_delta_norm'])
                diagnostics.append(dict(update=(block-1)*block_updates+j+1,block=block,coefficient=used,**info,**stats))
            training_steps+=collector.steps;training_episodes.extend(collector.episodes)
            discarded=sum(a['steps']>0 for a in collector.acc)
        finally:collector.close()
        update=block*block_updates;candidate=out/f'candidate{update}.pt'
        torch.save(dict(**snapshot(p,opt),config=cfg,method=method,seed=seed,updates=update),candidate)
        evaluations=[]
        for case in PROTECT[method]:
            ref_path=reference_root/f'block{block}'/case/'result.json';ref=json.loads(ref_path.read_text())
            ev=evaluate(p,cfg,panel_seed(seed,block),case,out/'selection'/f'block{block}'/case,episodes)
            selection_steps+=ev['physical_steps'];reference_charge+=ref['physical_steps']
            evaluations.append(dict(case=case,reference_path=str(ref_path.relative_to(ROOT)),reference_sha256=sha(ref_path),
                candidate_path=str((out/'selection'/f'block{block}'/case/'result.json').relative_to(ROOT)),
                **compare(ev,ref)))
        accepted=all(r['passed'] for r in evaluations)
        if not accepted:load(p,opt,anchor)
        if PROTECT[method]:confidence=min(1.,confidence*RECOVER) if accepted else max(MIN_CONFIDENCE,confidence*SHRINK)
        decisions.append(dict(block=block,update=update,accepted=accepted,checks=evaluations,coefficient=used,
            confidence_before=q_before,confidence_after=confidence,reset_seed=reset_seed,discarded_partial_episodes=discarded,
            candidate=str(candidate.relative_to(ROOT)),candidate_sha256=sha(candidate)))
        save(update)
        (out/'progress.json').write_text(json.dumps(dict(update=update,updates=updates,training_steps=training_steps,
            selection_steps=selection_steps,reference_charge=reference_charge,accepted=accepted,seconds=time.perf_counter()-started)))
    budget=max((r for r in ledger if r['total_steps']<=BUDGET),key=lambda r:r['update'])
    result=dict(method=method,seed=seed,config=cfg,updates=updates,actual_device='cuda:0',startup=startup,
        training_steps=training_steps,selection_steps=selection_steps,reference_charge=reference_charge,
        total_charged_steps=training_steps+selection_steps+reference_charge,ledger=ledger,budget_endpoint=budget,
        decisions=decisions,diagnostics=diagnostics,training_episodes=training_episodes,seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
