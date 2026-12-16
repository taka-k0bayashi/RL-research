import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.efficiency_transfer.verify_results import equal, verify_audit
from .run_experiment import ROOT,HERE,sha,source,configured,rules
from .learner import coefficients,feasible,dual_step,margin_weight
from .audit import specs,key,checkpoint
from .analyze_results import build


def verify_path(path, trial=False):
    result=json.loads((path/'result.json').read_text());cfg=result['config'];method=result['method'];seed=result['seed']
    for name,digest in json.loads((path/'manifest.json').read_text()).items():assert sha(path/name)==digest,name
    if not trial:
        assert cfg==configured(method)
        for name,digest in json.loads((path/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest,name
    start=json.loads((path/'startup.json').read_text())
    assert start['actual_device']==result['actual_device']=='cuda:0' and start['allocated_bytes']>0 and start['environments']==16
    assert start['initial_controls']==list(coefficients(method)) and not start['exact_physics_resume']
    assert result['executed_steps']==cfg['updates']*cfg['environments']*cfg['rollout_steps']
    assert len(result['diagnostics'])==cfg['updates']
    for i,d in enumerate(result['diagnostics'],1):
        assert d['update']==i and d['total_steps']==i*cfg['environments']*cfg['rollout_steps']
        assert all(np.isfinite(d[k]) for k in ['actor_delta_norm','approximate_kl','clip_fraction','update_seconds','rollout_seconds']) and d['actor_delta_norm']>0
        assert np.isfinite(d['controls'][:3]).all() and min(d['controls'][:3])>=0
    assert result['audit_steps']==sum(a['executed_steps'] for a in result['evaluations'])
    assert result['selection_steps']==sum(d['candidate']['executed_steps'] for d in result['decisions'])
    first=torch.load(path/'step0.pt',map_location='cpu',weights_only=True)
    last=torch.load(path/f"step{cfg['updates']}.pt",map_location='cpu',weights_only=True)
    assert last['updates']==cfg['updates'] and last['executed_steps']==result['executed_steps'] and not last['resume_supported']
    for tensor in last['policy'].values():assert torch.isfinite(tensor).all()
    parent=source(method,seed)
    if parent:
        saved=torch.load(parent,map_location='cpu',weights_only=True)
        for k in ['policy','optimizer','torch_rng','cuda_rng']:equal(first[k],saved[k])
        assert start['source_sha256']==sha(parent) and not start['normalizer_reinitialized'] and start['optimizer_state_count']>0
        assert start['environment_reset_seed']==seed+(200 if method.startswith('F') else 100)
    else: assert not first['optimizer']['state'] and start['environment_reset_seed']==seed
    if method in ['F4', 'F5']:
        interval=2 if trial else rules()['selection_interval'];n=2 if trial else rules()['selection_episodes']
        assert len(result['decisions'])==cfg['updates']//interval
        q=result['qualification'];assert q['eligible'] and q['sha256']==sha(parent)
        controls=list(coefficients(method));retained=q['evaluation'];anchor=first
        for d in result['decisions']:
            assert d['candidate']['episodes']==n and d['selection_seed']==102000000+seed*10000+d['update']*100
            assert d['dense_floor']==q['dense_floor']
            if method=='F5':controls[1]=margin_weight(retained['goal_fraction'],q['evaluation']['goal_fraction'],q['dense_floor'])
            assert d['controls']==controls
            assert d['accepted']==(method!='F5' or feasible(d['candidate'],q['dense_floor'],rules()))
            if method=='F4':controls[0],controls[2]=dual_step(controls[0],controls[2],d['candidate'],q['dense_floor'],rules())
            if method=='F5':
                state=torch.load(path/f"block{d['update']}.pt",map_location='cpu',weights_only=True)
                if not d['accepted']:
                    for k in ['policy','optimizer','torch_rng','cuda_rng']:equal(state[k],anchor[k])
                else:retained=d['candidate']
                anchor=state
        if method=='F5':
            for k in ['policy','optimizer','torch_rng','cuda_rng']:equal(last[k],anchor[k])
            assert len(result['reset_log'])==sum(not d['accepted'] for d in result['decisions'])
            for d in result['reset_log']:assert d['seed']==seed+200+1000*d['update'] and 0<=d['discarded_partial_episodes']<=16
    else:assert not result['decisions']
    final=[a for a in result['evaluations'] if a['update']==cfg['updates']]
    assert len(final)==2 and all(a['episodes']==cfg['final_evaluation_episodes'] for a in final)
    for ep in result['training_episodes']:
        assert ep['terminated'] or ep['truncated']
        assert ep['steps']<=500 and not(ep['success'] and ep['terminated'])
    return dict(complete=True,actual_device='cuda:0',updates=cfg['updates'],training_steps=result['executed_steps'],restoration_verified=True,decisions_verified=True)


def suite(raw,report):
    count=updates=steps=0
    expected={f'{m}-seed{s}' for m in [*[f'F{i}' for i in range(6)],'E2','E3','E4','E5'] for s in [0,1,2]}
    # E2-E4 are three suffix branches and E5 is the only cold branch.
    assert len(expected)==30
    for folder in (raw/'paths').iterdir():
        assert folder.name in expected
        proof=verify_path(folder);count+=1;updates+=proof['updates'];steps+=proof['training_steps']
    assert {p.name for p in (raw/'paths').iterdir()}==expected
    assert count==30 and updates==4608 and steps==9437184
    for spec in specs():
        folder=raw/'audit'/key(spec);proof=verify_audit(folder);meta=json.loads((folder/'audit.json').read_text())
        assert proof['episodes']==rules()['final_episodes'] and meta['spec']==spec
        assert meta['checkpoint']==str(checkpoint(raw,spec).relative_to(ROOT))
        assert meta['reset_seed']==105000000+spec['seed']*1000 and meta['epsilon_seed']==106000000+spec['seed']
    assert {p.name for p in (raw/'audit').iterdir()}=={key(s) for s in specs()}
    tables,provenance,resets=build(raw)
    for name,rows in tables.items():
        with (report/f'{name}.csv').open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        assert actual==[{k:str(v) for k,v in row.items()} for row in rows],name
    assert json.loads((report/'provenance.json').read_text())==provenance
    assert json.loads((report/'resets.json').read_text())==resets
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert sum(f.stat().st_size for f in report.iterdir())<6000000
    return dict(complete=True,new_paths=count,new_updates=updates,new_training_steps=steps,audit_conditions=len(specs()),
                audit_episodes=len(specs())*rules()['final_episodes'],actual_device='cuda:0',all_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify_path(a.input)))
