"""Full source/rollback equality, paired guard decisions and raw evaluation checks."""
import json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.purpose_controls.analyze import read
from .learner import compare
from .settings import *


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def verify(raw,out):
    raw,out=Path(raw),Path(out);evaluated={};trace_count=0
    def ev(path):
        nonlocal trace_count
        path=Path(path)
        if str(path) in evaluated:return evaluated[str(path)]
        r=json.loads(path.read_text());assert r['actual_device']=='cuda:0' and r['allocated_bytes']>0
        assert len(r['rows'])==r['episodes'];steps=0
        for row in r['rows']:
            trace=path.parent/f"episode{row['episode']}.npz";assert sha(trace)==r['traces'][trace.name]
            with np.load(trace) as data:
                f=data['features'];assert np.isfinite(f).all() and np.isfinite(data['action']).all()
                fall=bool(data['ends'][-1,0]);rmse=float(np.sqrt(f[:,10].mean()));mask=(f[:,6]>=.75)&(f[:,6]<1.25)&(abs(f[:,7])<=.5)
                assert row['length']==len(f) and row['fall']==fall
                assert row['success']==bool(not fall and len(f)==500 and f[-1,8]>=5 and rmse<=.5)
                assert row['matched_steps']==int(mask.sum())
                np.testing.assert_allclose([row['goal_fraction'],row['work'],row['torque_square'],row['matched_work'],row['matched_torque_square']],
                    [f[:,9].sum()/10,f[:,1].sum(),f[:,0].sum(),f[mask,1].sum(),f[mask,0].sum()],rtol=1e-12,atol=1e-8)
                steps+=len(f);trace_count+=1
        assert steps==r['physical_steps']
        assert r['goal_fraction']==float(np.mean([x['goal_fraction'] for x in r['rows']]))
        for metric in ['fall','success']:assert r[metric]==float(np.mean([x[metric] for x in r['rows']]))
        for impulse in r['impulses']:assert abs(impulse['momentum_change']-impulse['mass']*impulse['strength'])<2e-4
        evaluated[str(path)]=r;return r
    total_ref=0;total_training=0;total_selection=0;audits_steps=0;rejected=0
    for seed in range(100,110):
        refroot=raw/'references'/f'seed{seed}';bank=json.loads((refroot/'result.json').read_text())
        qualification=ev(refroot/'qualification/result.json');assert qualification['success']>=.8 and qualification['fall']<=.2 and bank['qualified']
        assert qualification['panel']==panel_seed(seed,kind='qualification')
        total_ref+=qualification['physical_steps'];assert len(bank['records'])==40 and bank['evaluation_leaves_policy_RNG_unchanged']
        assert sha(ROOT/bank['source'])==bank['source_sha256']
        source=torch.load(ROOT/bank['source'],map_location='cpu',weights_only=True)
        for record in bank['records']:
            path=ROOT/record['result'];assert sha(path)==record['sha256'];reference=ev(path)
            assert reference['panel']==panel_seed(seed,record['block']);total_ref+=reference['physical_steps']
        candidates=[]
        for method in METHODS:
            folder=raw/'paths'/f'{method}-seed{seed}';r=json.loads((folder/'result.json').read_text())
            assert r['actual_device']=='cuda:0' and r['startup']['allocated_bytes']>0 and r['updates']==128
            assert r['training_steps']==262144 and len(r['diagnostics'])==128 and len(r['decisions'])==8 and len(r['ledger'])==9
            assert r['startup']['source_sha256']==bank['source_sha256'] and r['startup']['source_qualified']
            initial=torch.load(folder/'step0.pt',map_location='cpu',weights_only=True)
            for k in ['policy','optimizer','torch_rng','cuda_rng']:assert equal(initial[k],source[k])
            assert all(d['actor_delta_norm']>0 and np.isfinite(d['actor_delta_norm']) for d in r['diagnostics'])
            q=1.;selection=0;reference_charge=0
            for d in r['decisions']:
                update,block=d['update'],d['block'];assert update==block*16 and d['confidence_before']==q
                expected_weight=0. if method=='L0' else r['startup']['coefficient']*q
                assert d['coefficient']==expected_weight
                assert [x['case'] for x in d['checks']]==PROTECT[method]
                passed=[]
                for c in d['checks']:
                    assert sha(ROOT/c['reference_path'])==c['reference_sha256']
                    reference=ev(ROOT/c['reference_path']);candidate=ev(ROOT/c['candidate_path'])
                    assert candidate['panel']==panel_seed(seed,block) and candidate['episodes']==16
                    computed=compare(candidate,reference)
                    for k,v in computed.items():assert c[k]==v
                    passed.append(computed['passed']);selection+=candidate['physical_steps'];reference_charge+=reference['physical_steps']
                assert d['accepted']==all(passed)
                q=min(1.,q*RECOVER) if d['accepted'] else max(MIN_CONFIDENCE,q*SHRINK)
                if not PROTECT[method]:q=1.
                assert d['confidence_after']==q and d['reset_seed']==seed+700+block*10000
                candidate=torch.load(ROOT/d['candidate'],map_location='cpu',weights_only=True);assert sha(ROOT/d['candidate'])==d['candidate_sha256']
                kept=torch.load(folder/f'step{update}.pt',map_location='cpu',weights_only=True)
                expected=candidate if d['accepted'] else torch.load(folder/f'step{update-16}.pt',map_location='cpu',weights_only=True)
                for k in ['policy','optimizer','torch_rng','cuda_rng']:assert equal(kept[k],expected[k])
                rejected+=int(not d['accepted'])
                ledger=next(x for x in r['ledger'] if x['update']==update)
                assert ledger['selection_steps']==selection and ledger['reference_charge']==reference_charge
            assert r['selection_steps']==selection and r['reference_charge']==reference_charge
            for ledger in r['ledger']:
                assert sha(ROOT/ledger['checkpoint'])==ledger['sha256']
                assert ledger['training_steps']==ledger['update']*2048
                assert ledger['total_steps']==ledger['training_steps']+ledger['selection_steps']+ledger['reference_charge']
            assert r['budget_endpoint']==max((x for x in r['ledger'] if x['total_steps']<=BUDGET),key=lambda x:x['update'])
            if method!='L0':candidates.append(torch.load(folder/'candidate16.pt',map_location='cpu',weights_only=True))
            total_training+=r['training_steps'];total_selection+=selection
            amap=json.loads((folder/'audit_map.json').read_text());assert amap['budget_update']==r['budget_endpoint']['update'] and amap['final_update']==128
            updates={128,amap['budget_update']};assert len(amap['audits'])==len(updates)*len(AUDIT_CASES)
            for a in amap['audits']:
                assert a['update'] in updates and sha(ROOT/a['checkpoint'])==a['checkpoint_sha256'] and sha(ROOT/a['result'])==a['sha256']
                audit=ev(ROOT/a['result']);assert audit['panel']==panel_seed(seed,kind='audit') and audit['episodes']==16
                audits_steps+=audit['physical_steps']
        for c in candidates[1:]:
            for k in ['policy','optimizer','torch_rng','cuda_rng']:assert equal(c[k],candidates[0][k])
        amap=json.loads((raw/'source_audits'/f'seed{seed}'/'audit_map.json').read_text());assert len(amap['audits'])==7
        for a in amap['audits']:
            assert sha(ROOT/a['result'])==a['sha256'];audit=ev(ROOT/a['result']);audits_steps+=audit['physical_steps']
    execution=json.loads((raw/'execution.json').read_text())
    assert total_training==13107200==execution['training_steps'] and total_ref==execution['shared_reference_steps']
    assert total_selection==execution['selection_steps'] and audits_steps==execution['audit_steps']
    assert execution['actual_total_steps']==total_training+total_ref+total_selection+audits_steps
    assert len(read(out/'seed_metrics.csv'))==770 and len(read(out/'episodes.csv'))==12320
    assert len(read(out/'decisions.csv'))==400
    for a in json.loads((out/'provenance.json').read_text())['artifacts']:assert sha(ROOT/a['path'])==a['sha256']
    for a in json.loads((out/'pilot_experience.json').read_text())['records']:assert sha(ROOT/a['path'])==a['sha256']
    proof=dict(passed=True,training_paths=50,updates_per_path=128,training_steps=total_training,selection_steps=total_selection,
        shared_reference_steps=total_ref,audit_steps=audits_steps,actual_total_steps=execution['actual_total_steps'],
        qualified_sources=10,full_source_states_verified=50,first_candidates_identical_verified=True,
        actual_cuda_updates_verified=True,guard_decisions_recomputed=400,rejected_full_states_verified=rejected,
        raw_evaluation_episodes_verified=trace_count,equal_budget_endpoints_verified=50,independent_audit_panels_verified=True)
    (out/'verification.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'},indent=2))
    return proof
