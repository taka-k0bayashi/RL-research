import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.protected_directions.learner import MixedCollector,full_equal,create,compare,snapshot,load
from studies.reward_design.locomotion2d.protected_directions.settings import REFERENCE_ROOT,WORK_COEFFICIENT,PROTECTED,panel_seed,BUDGET
from studies.reward_design.locomotion2d.protected_directions.direction import flatten,actor_parameters
from studies.reward_design.locomotion2d.robust_efficiency.evaluate import evaluate
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha

METHODS=['N0','N1','N2','N3']
MULTIPLIERS={'N0':0.,'N1':.1,'N2':.3,'N3':.1}


def train(method,seed,out,blocks=8):
    assert method in METHODS
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent=create(seed);refroot=ROOT/REFERENCE_ROOT/f'seed{seed}'
    meta=json.loads((refroot/'result.json').read_text());assert meta['qualified'] and meta['source_sha256']==sha(parent)
    training_steps=0;selection_steps=0;reference_charge=meta['qualification']['physical_steps']
    ledger=[];decisions=[];diagnostics=[];accepted_nonzero=0
    startup=dict(method=method,seed=seed,actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),
        source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),mixed_envs=[6,5,5],blocks=blocks,
        coefficient=WORK_COEFFICIENT*MULTIPLIERS[method],fixed_coefficient=True,exact_physics_resume=False,
        source_qualification_charge=reference_charge)
    (out/'startup.json').write_text(json.dumps(startup,indent=2))
    def save(update):
        path=out/f'step{update}.pt';torch.save(dict(**snapshot(p,opt),config=cfg,method=method,seed=seed,updates=update,resume_supported=False),path)
        ledger.append(dict(update=update,checkpoint=str(path.relative_to(ROOT)),sha256=sha(path),training_steps=training_steps,
            selection_steps=selection_steps,reference_charge=reference_charge,total_steps=training_steps+selection_steps+reference_charge,
            nonzero_accepted=accepted_nonzero))
    save(0);initial=torch.load(out/'step0.pt',weights_only=True,map_location='cpu');anchor=snapshot(p,opt)
    assert all(full_equal(anchor[k],initial[k]) for k in anchor)
    for block in range(1,blocks+1):
        anchor=snapshot(p,opt);before=flatten(actor_parameters(p)).detach().clone()
        collector=MixedCollector(p,cfg,seed+700+block*10000,startup['coefficient']);load(p,opt,anchor)
        try:
            for j in range(16):
                batch,_=collector.collect('composite');stats=base.update(p,opt,batch,cfg);p.observe(batch['raw_obs'])
                assert stats['actor_delta_norm']>0 and np.isfinite(stats['actor_delta_norm'])
                diagnostics.append(dict(block=block,within_block=j+1,**stats))
            training_steps+=collector.steps;discarded=sum(a['steps']>0 for a in collector.acc)
        finally:collector.close()
        delta=float((flatten(actor_parameters(p)).detach()-before).norm().item());assert delta>0
        candidate=out/f'candidate{block*16}.pt';torch.save(snapshot(p,opt),candidate)
        checks=[]
        for case in (PROTECTED if method=='N3' else []):
            refpath=refroot/f'block{block}'/case/'result.json';ref=json.loads(refpath.read_text())
            path=out/'selection'/f'block{block}'/case
            ev=evaluate(p,cfg,panel_seed(seed,block),case,path,16)
            selection_steps+=ev['physical_steps'];reference_charge+=ref['physical_steps']
            checks.append(dict(case=case,candidate_path=str((path/'result.json').relative_to(ROOT)),
                reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath),**compare(ev,ref)))
        accepted=all(c['passed'] for c in checks)
        if not accepted:load(p,opt,anchor);assert full_equal(anchor,snapshot(p,opt))
        else:accepted_nonzero+=1
        decisions.append(dict(block=block,update=block*16,accepted=accepted,nonzero=True,actor_delta_norm=delta,
            coefficient=startup['coefficient'],confidence_before=1.,width_before=1.,checks=checks,candidate=str(candidate.relative_to(ROOT)),
            candidate_sha256=sha(candidate),discarded_partial_episodes=discarded))
        save(block*16)
        (out/'progress.json').write_text(json.dumps(dict(block=block,blocks=blocks,accepted=accepted,seconds=time.perf_counter()-started)))
    result=dict(method=method,seed=seed,startup=startup,actual_device='cuda:0',source_full_state_verified=True,
        training_steps=training_steps,selection_steps=selection_steps,reference_charge=reference_charge,
        total_charged_steps=training_steps+selection_steps+reference_charge,ppo_update_calls=blocks*16,
        natural_update_calls=0,nonzero_accepted=accepted_nonzero,ledger=ledger,decisions=decisions,diagnostics=diagnostics,
        budget_endpoint=max((r for r in ledger if r['total_steps']<=BUDGET),key=lambda r:r['update']),seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
