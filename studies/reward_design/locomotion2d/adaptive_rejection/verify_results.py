"""Checks for actual CUDA work, rollback state, and history-dependent controls."""
import json
import numpy as np
import torch
from studies.reward_design.locomotion2d.efficiency_transfer.verify_results import equal,verify_audit
from studies.reward_design.locomotion2d.performance_protection.learner import feasible,margin_weight
from .controller import Feedback
from .run_experiment import ROOT,mode,rules,sha,select_budget


def verify_path(folder):
    r=json.loads((folder/'result.json').read_text());settings=rules();spec=mode(r['method'])
    assert not r['trial'] and not r['force_reject_test_only']
    assert r['actual_device']=='cuda:0' and r['executed_steps']==262144
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest
    for name,digest in json.loads((folder/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest
    startup=json.loads((folder/'startup.json').read_text())
    assert startup['allocated_bytes']>0 and startup['environments']==16 and startup['optimizer_state_count']>0
    q=r['qualification'];assert sha(ROOT/q['checkpoint'])==q['checkpoint_sha256']
    first=torch.load(folder/'step0.pt',map_location='cpu',weights_only=True)
    source=torch.load(ROOT/q['checkpoint'],map_location='cpu',weights_only=True)
    for key in ['policy','optimizer','torch_rng','cuda_rng']:equal(first[key],source[key])
    assert len(r['diagnostics'])==128 and r['config']['updates']==128
    for d in r['diagnostics']:
        assert d['actor_delta_norm']>0 and np.isfinite(d['actor_delta_norm'])
        assert all(np.isfinite(d[k]) for k in ['approximate_kl','clip_fraction'])
    assert r['total_suffix_steps']==r['executed_steps']+r['monitor_steps']+r['selection_steps']
    assert r['monitor_steps']==sum(a['executed_steps'] for a in r['monitors'])
    assert r['selection_steps']==sum(a['candidate']['executed_steps'] for a in r['decisions'])
    assert [d['update'] for d in r['ledger']]==list(range(0,129,8))
    for entry in r['ledger']:
        assert entry['training_steps']==entry['update']*2048
        assert entry['total_steps']==entry['training_steps']+entry['monitor_steps']+entry['selection_steps']
        assert sha(ROOT/entry['checkpoint'])==entry['checkpoint_sha256']
    assert r['budget_endpoint']==select_budget(r['ledger'],settings['experience_budget'])
    f=Feedback();retained=q['evaluation'];anchor=first
    for d in r['decisions']:
        expected=margin_weight(retained['goal_fraction'],q['evaluation']['goal_fraction'],q['dense_floor'],1.)*f.confidence
        assert d['efficiency_weight']==expected
        assert d['confidence_before']==f.confidence and d['width_before']==f.width
        assert d['accepted']==d['feasible']==feasible(d['candidate'],q['dense_floor'],settings)
        if spec['feedback']:f.observe(d['accepted'],spec['width'])
        assert d['confidence_after']==f.confidence and d['width_after']==f.width
        saved=torch.load(folder/f"step{d['update']}.pt",map_location='cpu',weights_only=True)
        assert saved['feedback']==dict(confidence=f.confidence,width=f.width)
        if d['accepted']:retained=d['candidate'];anchor=saved
        else:
            for key in ['policy','optimizer','torch_rng','cuda_rng']:equal(saved[key],anchor[key])
    assert len(r['resets'])==sum(not d['accepted'] for d in r['decisions'])
    assert len(r['decisions'])==(16 if spec['margin'] else 0)
    return dict(passed=True,method=r['method'],seed=r['seed'],updates=128,training_steps=r['executed_steps'])
