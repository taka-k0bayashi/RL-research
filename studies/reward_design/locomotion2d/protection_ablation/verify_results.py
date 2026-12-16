import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.efficiency_transfer.verify_results import equal,verify_audit
from studies.reward_design.locomotion2d.performance_protection.learner import feasible,margin_weight
from .run_experiment import ROOT,HERE,sha,rules,mode,configured,select_budget
from .audit_plan import make_plan,unique_pools
from .analyze_results import build


def verify_path(folder,trial=False):
    result=json.loads((folder/'result.json').read_text());cfg=result['config'];method=result['method'];seed=result['seed'];spec=mode(method)
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    if not trial:
        assert not result['trial'] and not result['force_reject_test_only']
        assert cfg==configured(cfg['updates'])
        for name,digest in json.loads((folder/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest,name
    startup=json.loads((folder/'startup.json').read_text());assert startup['actual_device']==result['actual_device']=='cuda:0'
    assert startup['allocated_bytes']>0 and startup['environments']==16 and startup['spec']==spec and not startup['exact_physics_resume']
    assert startup['initial_controls']==[1.,spec['maximum'],0.,False]
    assert result['executed_steps']==cfg['updates']*cfg['environments']*cfg['rollout_steps'] and len(result['diagnostics'])==cfg['updates']
    for i,d in enumerate(result['diagnostics'],1):
        assert d['update']==i and d['total_steps']==i*cfg['environments']*cfg['rollout_steps']
        assert all(np.isfinite(d[k]) for k in ['actor_delta_norm','approximate_kl','clip_fraction','rollout_seconds','update_seconds']) and d['actor_delta_norm']>0
        assert 0<=d['controls'][1]<=spec['maximum']
    first=torch.load(folder/'step0.pt',weights_only=True,map_location='cpu')
    last=torch.load(folder/f"step{cfg['updates']}.pt",weights_only=True,map_location='cpu')
    assert last['updates']==cfg['updates'] and last['executed_steps']==result['executed_steps'] and not last['resume_supported']
    assert last['cumulative_updates']==result['source_updates']+cfg['updates']
    for value in last['policy'].values():assert torch.isfinite(value).all()
    if startup['source']:
        parent=ROOT/startup['source'];assert sha(parent)==startup['source_sha256']
        saved=torch.load(parent,weights_only=True,map_location='cpu')
        for name in ['policy','optimizer','torch_rng','cuda_rng']:equal(first[name],saved[name])
        assert not startup['normalizer_reinitialized'] and startup['optimizer_state_count']>0
    else:assert startup['normalizer_reinitialized'] and not first['optimizer']['state']
    interval=2 if trial else rules()['selection_interval'];monitor_interval=4 if trial else rules()['monitor_interval']
    monitor_n=2 if trial else rules()['monitor_episodes'];select_n=2 if trial else rules()['selection_episodes']
    assert [d['update'] for d in result['monitors']]==[0,*range(monitor_interval,cfg['updates']+1,monitor_interval)]
    assert all(d['episodes']==monitor_n for d in result['monitors'])
    assert result['monitor_steps']==sum(d['executed_steps'] for d in result['monitors'])
    assert result['selection_steps']==sum(d['candidate']['executed_steps'] for d in result['decisions'])
    assert result['total_suffix_steps']==result['executed_steps']+result['monitor_steps']+result['selection_steps']
    assert [r['update'] for r in result['ledger']]==[0,*range(interval,cfg['updates']+1,interval)]
    for row in result['ledger']:
        assert row['training_steps']==row['update']*cfg['environments']*cfg['rollout_steps']
        assert row['monitor_steps']==sum(d['executed_steps'] for d in result['monitors'] if d['update']<=row['update'])
        assert row['selection_steps']==sum(d['candidate']['executed_steps'] for d in result['decisions'] if d['update']<=row['update'])
        assert row['total_steps']==row['training_steps']+row['monitor_steps']+row['selection_steps']
        assert row['checkpoint']==str((folder/f"step{row['update']}.pt").relative_to(ROOT)) and row['checkpoint_sha256']==sha(ROOT/row['checkpoint'])
    if method.startswith('G'):
        q=result['qualification'];assert q['eligible'] and q['seed']==seed and q['checkpoint_sha256']==startup['source_sha256']
        assert startup['environment_reset_seed']==seed+200 and q['source_updates']==result['source_updates']
        assert result['budget_endpoint']==select_budget(result['ledger'],rules()['experience_budget'])
        retained=q['evaluation'];anchor=first
        if spec['margin']:
            assert [d['update'] for d in result['decisions']]==list(range(interval,cfg['updates']+1,interval))
            for d in result['decisions']:
                expected=margin_weight(retained['goal_fraction'],q['evaluation']['goal_fraction'],q['dense_floor'],spec['maximum'])
                assert d['efficiency_weight']==expected and d['dense_floor']==q['dense_floor']
                assert d['candidate']['episodes']==select_n and d['evaluation_seed']==118000000+seed*100000+d['update']*100
                assert d['feasible']==feasible(d['candidate'],q['dense_floor'],rules())
                assert d['accepted']==(not spec['reject'] or (d['feasible'] and not result['force_reject_test_only']))
                for stat in result['diagnostics'][d['update']-interval:d['update']]:assert stat['controls'][1]==expected
                state=torch.load(folder/f"step{d['update']}.pt",weights_only=True,map_location='cpu')
                if not d['accepted']:
                    for k in ['policy','optimizer','torch_rng','cuda_rng']:equal(state[k],anchor[k])
                else:retained=d['candidate']
                anchor=state
        else:assert not result['decisions'] and all(d['controls'][1]==spec['maximum'] for d in result['diagnostics'])
        assert len(result['resets'])==sum(not d['accepted'] for d in result['decisions'])
        for reset in result['resets']:assert reset['reset_seed']==seed+200+1000*reset['update'] and 0<=reset['discarded_partial_episodes']<=16
    else:
        assert not result['decisions'] and result['budget_endpoint'] is None
        assert startup['environment_reset_seed']==seed+(1000+result['source_updates'] if startup['source'] else 0)
    for ep in result['training_episodes']:assert ep['steps']<=500 and (ep['terminated'] or ep['truncated']) and not(ep['success'] and ep['terminated'])
    return dict(passed=True,actual_device='cuda:0',updates=cfg['updates'],training_steps=result['executed_steps'],
                manifest_sha256=sha(folder/'manifest.json'),source_restored=True,budget_verified=method.startswith('G'),rollback_verified=True)


def verify_sources(raw):
    selected=json.loads((raw/'source_selection.json').read_text());assert [q['seed'] for q in selected]==rules()['seeds']
    for q in selected:
        assert 1<=len(q['attempts'])<=3
        assert [a['source_updates'] for a in q['attempts']]==rules()['source_stages'][:len(q['attempts'])]
        for i,a in enumerate(q['attempts']):
            aq=json.loads((ROOT/a['qualification']).read_text());r=json.loads((ROOT/a['training']/'result.json').read_text())
            assert aq['seed']==q['seed'] and aq['source_updates']==a['source_updates']
            assert r['seed']==q['seed'] and r['method']==f"S{a['source_updates']}"
            assert aq['checkpoint']==str((ROOT/a['training']/f"step{r['config']['updates']}.pt").relative_to(ROOT))
            assert aq['evaluation_seed']==117000000+q['seed']*10000+a['source_updates']
            assert aq['evaluation']['episodes']==rules()['source_episodes'] and aq['actual_device']=='cuda:0' and aq['allocated_bytes']>0
            assert aq['checkpoint_sha256']==sha(ROOT/aq['checkpoint'])
            assert aq['eligible']==(aq['evaluation']['success']>=.95 and aq['evaluation']['fall_rate']<=.05)
            assert aq['dense_floor']==.95*aq['evaluation']['goal_fraction']
            assert r['config']['updates']==(384 if i==0 else 128) and r['source_updates']==(0 if i==0 else rules()['source_stages'][i-1])
            if i<len(q['attempts'])-1:assert not aq['eligible']
        assert q['checkpoint_sha256']==aq['checkpoint_sha256'] and q['eligible']==aq['eligible'] and q['dense_floor']==aq['dense_floor'] and q['source_updates']==aq['source_updates']
        if not q['eligible']:assert q['source_updates']==640
    expected={f'{m}-seed{q["seed"]}' for q in selected if q['eligible'] for m in rules()['methods']}
    assert {p.name for p in (raw/'paths').iterdir()}==expected
    expected_sources={Path(a['training']).name for q in selected for a in q['attempts']}
    assert {p.name for p in (raw/'source').iterdir()}==expected_sources
    for q in selected:
        if not q['eligible']:continue
        for method in rules()['methods']:
            rr=json.loads((raw/'paths'/f"{method}-seed{q['seed']}"/'result.json').read_text())
            assert rr['method']==method and rr['seed']==q['seed'] and rr['qualification']==q and rr['config']['updates']==128
    return selected


def verify_pool(raw,pool):
    plan=json.loads((raw/'audit_map.json').read_text());entry=unique_pools(plan)[pool];folder=raw/'audit'/pool
    proof=verify_audit(folder);meta=json.loads((folder/'audit.json').read_text())
    assert proof['episodes']==rules()['final_episodes'] and meta['checkpoint']==entry['checkpoint']
    assert meta['checkpoint_sha256']==entry['checkpoint_sha256']
    assert meta['spec']=={k:entry[k] for k in ['method','seed','noise','endpoint']}
    assert meta['reset_seed']==105000000+entry['seed']*1000 and meta['epsilon_seed']==106000000+entry['seed']
    return dict(passed=True,episodes=proof['episodes'],executed_steps=meta['executed_steps'],
                audit_meta_sha256=sha(folder/'audit.json'),trace_sha256=meta['trace_sha256'])


def verify_reports(raw,report):
    selected=verify_sources(raw);assert json.loads((raw/'audit_map.json').read_text())==make_plan(raw)
    tables,provenance,resets=build(raw)
    for name,rows in tables.items():
        with (report/f'{name}.csv').open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        assert actual==[{k:str(v) for k,v in row.items()} for row in rows],name
    assert json.loads((report/'provenance.json').read_text())==provenance and json.loads((report/'resets.json').read_text())==resets
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest,name
    assert (report/'RESULTS.md').is_file() and sum(p.stat().st_size for p in report.iterdir())<9000000
    return dict(passed=True,requested_seeds=len(selected),qualified_seeds=sum(q['eligible'] for q in selected),
                report_manifest_sha256=sha(report/'manifest.json'),all_tables_recomputed=True,budget_endpoints_verified=True)


def verify_completion(raw,report):
    """Bind independently computed per-condition proofs to unchanged artifacts."""
    for name,digest in json.loads((raw/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest,name
    selected=verify_sources(raw);plan=json.loads((raw/'audit_map.json').read_text());assert plan==make_plan(raw)
    sources=[ROOT/a['training'] for q in selected for a in q['attempts']]
    suffix=[raw/'paths'/f'{m}-seed{q["seed"]}' for q in selected if q['eligible'] for m in rules()['methods']]
    updates=steps=0
    for folder in sources+suffix:
        proof=json.loads((raw/'proofs/training'/f'{folder.name}.json').read_text());assert proof['passed'] and proof['actual_device']=='cuda:0'
        assert proof['manifest_sha256']==sha(folder/'manifest.json')
        for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
        updates+=proof['updates'];steps+=proof['training_steps']
    pools=unique_pools(plan);episodes=0
    assert {p.name for p in (raw/'audit').iterdir()}==set(pools)
    for pool in pools:
        folder=raw/'audit'/pool;proof=json.loads((raw/'proofs/audit'/f'{pool}.json').read_text());assert proof['passed']
        assert proof['audit_meta_sha256']==sha(folder/'audit.json') and proof['trace_sha256']==sha(folder/'traces.npz')
        episodes+=proof['episodes']
    report_proof=json.loads((raw/'proofs/report.json').read_text());assert report_proof['passed'] and report_proof['all_tables_recomputed']
    assert report_proof['report_manifest_sha256']==sha(report/'manifest.json')
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest,name
    return dict(complete=True,requested_seeds=len(selected),qualified_seeds=sum(q['eligible'] for q in selected),
                source_paths=len(sources),suffix_paths=len(suffix),total_new_updates=updates,total_training_steps=steps,
                logical_audit_conditions=len(plan),unique_audit_pools=len(pools),audit_episodes=episodes,
                actual_device='cuda:0',all_deliverables_verified=True,source_failures_reported=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--completion',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(verify_completion(a.input,a.report) if a.completion else verify_path(a.input)))
