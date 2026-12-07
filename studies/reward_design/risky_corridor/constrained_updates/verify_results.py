"""Recompute coverage, parameter deltas, raw inner products and experience counts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]


def rows(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def actor(path):
    with np.load(path,allow_pickle=False) as data:
        assert all(np.isfinite(data[k]).all() for k in data.files)
        return np.concatenate([data[k].ravel() for k in ['log_std']+[k for k in data.files if k.startswith('actor.')]])


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config'];pilot=run['mode']=='pilot'
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    assert run['actual_device']=='cuda:0' and run['allocated_bytes']>0
    summary=dict(complete=True,actual_device='cuda:0',mode=run['mode'],conditions=0,new_conditions=0,probe_rows=0)
    if run['mode'] in ['train','pilot']:
        conditions=json.loads((folder/'conditions.json').read_text())
        assert {(r['method'],r['seed']) for r in conditions}=={(m,s) for m in ['A0','A1','A2','A3','A4','A5'] for s in cfg['seeds']}
        for r in conditions:
            path=ROOT/r['checkpoint'];assert sha(path)==r['checkpoint_sha256']
            assert len(actor(path))>0
            ev=rows(folder/r['evaluation_file'])
            assert {(float(v['noise']),int(v['step'])) for v in ev if int(v['step'])==cfg['updates']}=={(0.,cfg['updates']),(1.,cfg['updates'])}
            for v in ev:
                assert int(v['episodes'])==cfg['evaluation_environments']
                assert np.isclose(float(v['failure']),int(v['failure_count'])/int(v['episodes']),atol=1e-7)
            if r['reused']:continue
            tag=f"{r['method']}-seed{r['seed']}"
            startup=json.loads((folder/f'startup-{tag}.json').read_text())
            assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0
            stats=rows(folder/f'diagnostics-{tag}.csv');assert len(stats)==cfg['updates']
            vectors=np.load(folder/f'vectors-{tag}.npz',allow_pickle=False)
            delta=vectors['deltas'].astype(np.float64);grad=vectors['gradients'].astype(np.float64)
            proposals=vectors['proposals'].astype(np.float64)
            assert np.isfinite(delta).all() and np.isfinite(grad).all() and np.isfinite(proposals).all()
            initial=actor(folder/f'checkpoints/{tag}-step0.npz').astype(np.float64)
            np.testing.assert_allclose(delta.sum(0),actor(path).astype(np.float64)-initial,atol=3e-6,rtol=1e-5)
            for i,stat in enumerate(stats):
                for key in ['actor_delta_norm','goal_dot_delta','cost_dot_delta','weight','linear_cost','accepted_kl']:
                    assert np.isfinite(float(stat[key]))
                np.testing.assert_allclose(grad[i,0]@delta[i],float(stat['goal_dot_delta']),atol=1e-6,rtol=1e-4)
                np.testing.assert_allclose(grad[i,1]@delta[i],float(stat['cost_dot_delta']),atol=1e-6,rtol=1e-4)
                if r['method']=='A5' and int(stat['linear_feasible']):
                    assert grad[i,0]@proposals[i,1]>=-2e-6
                    assert float(stat['cost'])+grad[i,1]@proposals[i,1]<=cfg['constraint']+2e-6
                if r['method'] in ['A4','A5']:
                    assert float(stat['accepted_kl'])<=cfg['kl_limit']+1e-8
                    if int(stat['accepted']):
                        before=float(stat['candidate_cost_before']);after=float(stat['candidate_cost_after'])
                        assert after<=cfg['constraint']+1e-8 if before<=cfg['constraint'] else after<before
                    else:assert np.linalg.norm(delta[i])<1e-12
            assert sum(int(v['main_steps']) for v in stats)==r['main_executed_steps']
            assert sum(int(v['main_failures']) for v in stats)==r['main_failures']
            for key in ['candidate_episodes','candidate_executed_steps','candidate_failures']:
                assert sum(int(v[key]) for v in stats)==r[key]
            # Rejecting every constrained candidate is a valid negative result,
            # not an incomplete experiment. The bounded CUDA trial separately
            # verifies functioning allocations and parameter updates.
            assert np.isfinite(r['actor_change_l2']) and r['actor_change_l2']>=0
        summary.update(conditions=len(conditions),new_conditions=sum(not r['reused'] for r in conditions),adam_deltas_verified=True)
    if run['mode'] in ['pilot','probes']:
        probes=rows(folder/'probes.csv');courses=rows(folder/'probe_courses.csv')
        identities=json.loads((folder/'checkpoint_inputs.json').read_text())
        expected=1 if pilot else 70
        assert len(identities)==expected and len(probes)==expected*len(cfg['probe_speeds'])*2 and len(courses)==len(probes)*5
        for identity in identities:assert sha(ROOT/identity['checkpoint'])==identity['sha256']
        keys=['method','seed','penalty','body_speed','noise']
        for row in probes:
            matched=[v for v in courses if all(v[k]==row[k] for k in keys)]
            assert len(matched)==5
            assert int(row['episodes'])==cfg['probe_episodes']==sum(int(v['episodes']) for v in matched)
            assert int(row['executed_steps'])==sum(int(v['executed_steps']) for v in matched)
            assert int(row['failure_count'])==sum(int(v['failure_count']) for v in matched)
        summary.update(probe_rows=len(probes),probe_checkpoints=len(identities),matched_speed_verified=True)
    if run['mode'] in ['pilot','feasibility']:
        rs=rows(folder/'feasibility.csv');assert len(rs)==len(cfg['seeds'])*4
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args()
    print(json.dumps(verify(a.input)))
