"""M0-M5; complete learner rollback, persistent rejection controls, charged ledgers."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal, kl_divergence
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.robust_efficiency.learner import create, compare, snapshot, load
from studies.reward_design.locomotion2d.robust_efficiency.evaluate import evaluate
from studies.reward_design.locomotion2d.terrain_energy.learner import Collector
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT, sha
from .settings import *
from .sample import sample
from .direction import propose, actor_parameters, flatten


class MixedCollector(Collector):
    def __init__(self, policy, cfg, seed, coefficient):
        self.policy=policy; self.cfg=cfg; self.seed=seed; self.steps=0; self.episodes=[]; self.serial=0
        assert cfg['environments']==16
        amplitudes=[0.]*6+[.01]*5+[.03]*5
        self.envs=[AmplitudeA2(base.options(cfg), a) for a in amplitudes]
        for env, amplitude in zip(self.envs, amplitudes):
            env.cost_kind='work'; env.coefficient=coefficient*16/6 if amplitude==0. else 0.
        self.obs=np.stack([e.reset(seed*100000+i) for i,e in enumerate(self.envs)])
        self.remaining=np.ones(16,dtype=np.float32)
        self.acc=[dict(steps=0,goal=0.,weighted=0.,squared_error=0.,distance=0.,danger_steps=0) for _ in self.envs]
        policy.observe(torch.as_tensor(self.obs,device='cuda'))


def full_equal(a, b):
    if torch.is_tensor(a): return torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict): return a.keys()==b.keys() and all(full_equal(a[k],b[k]) for k in a)
    if isinstance(a, (list,tuple)): return len(a)==len(b) and all(full_equal(x,y) for x,y in zip(a,b))
    return a==b


def shrink_policy(p, opt, anchor, candidate, raw, width):
    """Include RMS in the policy interpolation and KL; retain anchor Adam if shrunk."""
    load(p,opt,anchor)
    with torch.no_grad():
        dist=p.distribution(p.normalize(raw)); old=Normal(dist.loc.detach(),dist.scale.detach())
    fraction=width
    for _ in range(12):
        state={k:anchor['policy'][k]+fraction*(candidate['policy'][k]-anchor['policy'][k]) for k in anchor['policy']}
        p.load_state_dict(state)
        with torch.no_grad(): kl=kl_divergence(old,p.distribution(p.normalize(raw))).sum(-1).mean().item()
        if np.isfinite(kl) and kl<=.01: break
        fraction*=.5
    else:
        load(p,opt,anchor); return dict(fraction=0.,actual_kl=0.,status='kl_backtracking_failed')
    if fraction==1.: opt.load_state_dict(candidate['optimizer'])
    # Learning randomness consumed by the proposal must survive a successful interpolation.
    torch.set_rng_state(candidate['torch_rng']);torch.cuda.set_rng_state(candidate['cuda_rng'])
    return dict(fraction=fraction,actual_kl=kl,status='interpolated',adam_anchor_retained=fraction!=1.)


def train(method, seed, out, blocks=8, proposal_episodes=16, numerical_check=False):
    assert method in METHODS
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent=create(seed)
    reference_root=ROOT/REFERENCE_ROOT/f'seed{seed}'
    reference_record=json.loads((reference_root/'result.json').read_text())
    assert reference_record['qualified'] and reference_record['source_sha256']==sha(parent)
    confidence=1.;width=1.;training_steps=0;selection_steps=0
    # Every standalone arm needs the same source qualification, even without a gate.
    reference_charge=reference_record['qualification']['physical_steps']
    decisions=[];ledger=[];diagnostics=[];nonzero_accepted=0;ppo_calls=0;natural_calls=0
    startup=dict(actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),
        source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),blocks=blocks,
        proposal_episodes=proposal_episodes,exact_physics_resume=False,reference_reused=True,
        reference_record=str((reference_root/'result.json').relative_to(ROOT)),reference_record_sha256=sha(reference_root/'result.json'),
        update_unit='16_PPO_updates' if method!='M5' else 'one_MC_natural_proposal; coordinate16_is_not_PPO_updates',
        frozen_rms=method=='M5',mixed_envs=[6,5,5] if method=='M4' else None)
    (out/'startup.json').write_text(json.dumps(startup,indent=2))
    source=snapshot(p,opt)
    def save(update):
        path=out/f'step{update}.pt'
        torch.save(dict(**snapshot(p,opt),config=cfg,method=method,seed=seed,updates=update,
                        confidence=confidence,width=width,resume_supported=False),path)
        ledger.append(dict(update=update,checkpoint=str(path.relative_to(ROOT)),sha256=sha(path),
            training_steps=training_steps,selection_steps=selection_steps,reference_charge=reference_charge,
            total_steps=training_steps+selection_steps+reference_charge,nonzero_accepted=nonzero_accepted))
    save(0)
    # Compare the four inherited learner fields, excluding checkpoint metadata.
    initial=torch.load(out/'step0.pt',map_location='cpu',weights_only=True)
    assert all(full_equal(source[k],initial[k]) for k in source)
    for block in range(1,blocks+1):
        anchor=snapshot(p,opt); before_actor=flatten(actor_parameters(p)).detach().clone()
        q_before=confidence; width_before=width
        used=0. if method=='M0' else WORK_COEFFICIENT*(.1 if method=='M1' else confidence)
        reset_seed=seed+700+block*10000
        refs={case:json.loads((reference_root/f'block{block}'/case/'result.json').read_text()) for case in PROTECTED}
        info={};discarded=0
        if method=='M5':
            samples={}
            for case in PROTECTED:
                folder=out/'proposals'/f'block{block}'/case
                result=sample(p,cfg,proposal_panel(seed,block),case,folder,proposal_episodes)
                traces=[]
                for i in range(proposal_episodes):
                    with np.load(folder/f'episode{i}.npz') as data: traces.append({k:data[k] for k in data.files})
                samples[case]=(result,traces);training_steps+=result['physical_steps']
            info=propose(p,samples,refs,width,numerical_check and block==1);natural_calls+=1
            assert full_equal(anchor['optimizer'],opt.state_dict())
            for k,v in anchor['policy'].items():
                if k.startswith('critic.') or k.startswith('obs_'): assert torch.equal(v,p.state_dict()[k])
        else:
            collector=MixedCollector(p,cfg,reset_seed,used) if method=='M4' else Collector(p,cfg,reset_seed,False,'work',used)
            load(p,opt,anchor); raw=[]
            try:
                for j in range(16):
                    batch,metrics=collector.collect('composite');stats=base.update(p,opt,batch,cfg);p.observe(batch['raw_obs'])
                    assert stats['actor_delta_norm']>0 and np.isfinite(stats['actor_delta_norm'])
                    raw.append(batch['raw_obs'].reshape(-1,30)[::32].detach())
                    diagnostics.append(dict(block=block,within_block=j+1,**stats));ppo_calls+=1
                training_steps+=collector.steps;discarded=sum(a['steps']>0 for a in collector.acc)
            finally: collector.close()
            if method=='M3': info=shrink_policy(p,opt,anchor,snapshot(p,opt),torch.cat(raw),width)
        actor_delta=float((flatten(actor_parameters(p)).detach()-before_actor).norm().item())
        candidate=out/f'candidate{block*16}.pt';torch.save(snapshot(p,opt),candidate)
        checks=[]
        for case in ([] if method=='M1' else PROTECTED):
            folder=out/'selection'/f'block{block}'/case
            ev=evaluate(p,cfg,panel_seed(seed,block),case,folder,16);ref=refs[case]
            selection_steps+=ev['physical_steps'];reference_charge+=ref['physical_steps']
            refpath=reference_root/f'block{block}'/case/'result.json'
            checks.append(dict(case=case,candidate_path=str((folder/'result.json').relative_to(ROOT)),
                reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath),**compare(ev,ref)))
        accepted=all(x['passed'] for x in checks)
        if not accepted:
            load(p,opt,anchor);assert full_equal(anchor,snapshot(p,opt))
        elif actor_delta>0: nonzero_accepted+=1
        if method not in ['M0','M1','M5']:
            confidence=min(1.,confidence*RECOVER) if accepted else max(MIN_CONFIDENCE,confidence*SHRINK)
        if method in ['M3','M5']:
            width=min(1.,width*RECOVER) if accepted else max(1/256,width*SHRINK)
        decisions.append(dict(block=block,update=block*16,accepted=accepted,nonzero=actor_delta>0,
            actor_delta_norm=actor_delta,coefficient=used if method!='M5' else None,
            confidence_before=q_before,confidence_after=confidence,width_before=width_before,width_after=width,
            candidate=str(candidate.relative_to(ROOT)),candidate_sha256=sha(candidate),checks=checks,
            proposal=info,reset_seed=reset_seed,discarded_partial_episodes=discarded))
        save(block*16)
        (out/'progress.json').write_text(json.dumps(dict(block=block,blocks=blocks,accepted=accepted,
            nonzero_accepted=nonzero_accepted,seconds=time.perf_counter()-started)))
    result=dict(method=method,seed=seed,startup=startup,ledger=ledger,decisions=decisions,diagnostics=diagnostics,
        training_steps=training_steps,selection_steps=selection_steps,reference_charge=reference_charge,
        total_charged_steps=training_steps+selection_steps+reference_charge,
        budget_endpoint=max((r for r in ledger if r['total_steps']<=BUDGET),key=lambda x:x['update']),
        ppo_update_calls=ppo_calls,natural_update_calls=natural_calls,nonzero_accepted=nonzero_accepted,
        actual_device='cuda:0',source_full_state_verified=True,seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
