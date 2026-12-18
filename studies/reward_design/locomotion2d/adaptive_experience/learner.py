import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.protected_directions.learner import MixedCollector,full_equal,compare,snapshot,load
from studies.reward_design.locomotion2d.protected_directions.settings import REFERENCE_ROOT,WORK_COEFFICIENT,PROTECTED,panel_seed,BUDGET
from studies.reward_design.locomotion2d.protected_directions.direction import flatten,actor_parameters
from studies.reward_design.locomotion2d.robust_efficiency.evaluate import evaluate
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha

from studies.reward_design.locomotion2d.n_confirmation.source import create
from .sampling import AllocationCollector,allocate,MU,CASES
from .update import update,observe
from .paths import canonical_path

METHODS=['P0','P1','P2','P3','P4']
MULTIPLIERS={'P0':.1,'P1':.1,'P2':.1,'P3':.1,'P4':.1}


def train(method,seed,out,source_root,blocks=8):
    assert method in METHODS
    out=canonical_path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent,meta=create(seed,source_root)
    training_steps=0;selection_steps=0;reference_charge=meta['admission']['physical_steps']
    fixed_counts=np.array([5,5,6]) if method in ['P3','P4'] else np.array([6,5,5])
    ledger=[];decisions=[];diagnostics=[];accepted_nonzero=0;allocations=[];counts=fixed_counts.copy()
    startup=dict(method=method,seed=seed,actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),
        source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),mixed_envs=fixed_counts.tolist(),blocks=blocks,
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
        collector=AllocationCollector(p,cfg,seed+700+block*10000,counts,method,startup['coefficient']);load(p,opt,anchor)
        try:
            for j in range(16):
                batch,_=collector.collect('composite');stats=update(p,opt,batch,cfg);observe(p,batch['raw_obs'],batch['importance'])
                assert stats['actor_delta_norm']>0 and np.isfinite(stats['actor_delta_norm'])
                diagnostics.append(dict(block=block,within_block=j+1,**stats))
            training_steps+=collector.steps;discarded=sum(a['steps']>0 for a in collector.acc)
            events=[event for env in collector.envs for event in env.completed]
            assert sorted((e['length'],e['success']) for e in events)==sorted((e['steps'],e['success']) for e in collector.episodes)
            totals=np.array([sum(e['case']==i for e in events) for i in range(3)])
            successes=np.array([sum(e['case']==i and e['success'] for e in events) for i in range(3)])
            proposed,probability,desired=allocate(successes,totals)
            next_counts=fixed_counts.copy() if method in ['P0','P3','P4'] else proposed
            q=counts/16.;weights=MU/q if method in ['P2','P4'] else np.ones(3)
            flat_penalty=collector.envs[0].coefficient
            effective=q[0]*weights[0]*flat_penalty
            assert abs(effective-startup['coefficient'])<1e-12
            allocations.append(dict(block=block,counts=counts.tolist(),actual_step_q=q.tolist(),
                case_steps=(counts*2048).tolist(),completed_episodes=totals.tolist(),successful_episodes=successes.tolist(),
                empirical_episode_q=(totals/max(1,totals.sum())).tolist(),smoothed_success=probability.tolist(),
                desired_next_q=desired.tolist(),next_counts=next_counts.tolist(),importance=weights.tolist(),
                weighted_step_mass=float(q@weights),flat_penalty=flat_penalty,effective_flat_penalty=effective,
                discarded_partial_episodes=discarded))
            counts=next_counts
        finally:collector.close()
        delta=float((flatten(actor_parameters(p)).detach()-before).norm().item());assert delta>0
        candidate=out/f'candidate{block*16}.pt';torch.save(snapshot(p,opt),candidate)
        checks=[]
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
        natural_update_calls=0,nonzero_accepted=accepted_nonzero,ledger=ledger,decisions=decisions,diagnostics=diagnostics,allocations=allocations,
        budget_endpoint=max((r for r in ledger if r['total_steps']<=BUDGET),key=lambda r:r['update']),seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
