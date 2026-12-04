"""Recalculate saved Adam deltas and gradient inner products, not just exit status."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def read(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))


def check_vectors(path, rows):
    with np.load(path,allow_pickle=False) as vectors:
        assert set(vectors.files)=={'delta','goal','failure','residual','mc_goal'}
        shape=vectors['delta'].shape
        assert shape[0]==len(rows) and shape[1]>1000
        values={k:vectors[k].astype(np.float64) for k in vectors.files}
    assert all(v.shape==shape and np.isfinite(v).all() for v in values.values())
    for index,row in enumerate(rows):
        delta=values['delta'][index]
        for name,key,weight in [('goal','goal_dot_delta',1.),('failure','weighted_failure_dot_delta',20.),
                                ('residual','value_residual_dot_delta',1.),('mc_goal','mc_goal_dot_delta',1.)]:
            expected=float(values[name][index]@delta)*weight
            assert np.isclose(expected,float(row[key]),rtol=2e-4,atol=1e-6),(index,key,expected,row[key])
        assert np.isclose(np.linalg.norm(delta),float(row['actor_delta_norm']),rtol=1e-4,atol=1e-6)
        combined=values['goal'][index]+20*values['failure'][index]+values['residual'][index]
        assert np.isclose(combined@delta,float(row['total_surrogate_dot_delta']),rtol=2e-4,atol=1e-6)
    return values


def verify(output):
    run=json.loads((output/'run.json').read_text());config=run['config']
    assert run['device']=='cuda:0' and run['cuda_allocated_bytes']>0
    for name,sha in json.loads((output/'manifest.json').read_text()).items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest()==sha,name
    if run['mode']=='paired':
        rows=read(output/'paired_gradients.csv')
        expected={(seed,source,step,method) for seed in config['seeds'] for source,step in
                  [('initial',0),('R1',20),('R1',120),('PPO_standard',20),('PPO_standard',120)] for method in config['methods']}
        assert len(rows)==len(expected)
        assert {(int(r['seed']),r['source'],int(r['checkpoint']),r['method']) for r in rows}==expected
        for seed,source,step,_ in expected:
            group=[r for r in rows if int(r['seed'])==seed and r['source']==source and int(r['checkpoint'])==step]
            assert len({r['rollout_sha256'] for r in group})==1
            assert all(r['adam_state']=='fresh_zero_moments' for r in group)
        check_vectors(output/'paired_vectors.npz',rows)
        assert len(read(output/'historical_critic.csv'))==len(config['seeds'])*4
        return dict(complete=True,paired_rows=len(rows),actual_device=run['device'],adam_deltas_verified=True)
    conditions=json.loads((output/'conditions.json').read_text())
    expected={(m,s) for m in config['methods'] for s in config['seeds']}
    assert len(conditions)==len(expected) and {(r['method'],r['seed']) for r in conditions}==expected
    steps=sorted({0,config['updates'],*range(config['checkpoint_interval'],config['updates']+1,config['checkpoint_interval'])})
    for record in conditions:
        m,s=record['method'],record['seed']
        assert record['device']=='cuda:0' and record['updates']==config['updates'] and record['actor_change_l2']>0
        startup=json.loads((output/f'startup-{m}-seed{s}.json').read_text())
        assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0 and startup['parallel_environments']==config['environments']
        rows=read(output/f'diagnostics-{m}-seed{s}.csv')
        assert len(rows)==config['updates'] and [int(r['step']) for r in rows]==list(range(1,config['updates']+1))
        for r in rows:
            assert all(np.isfinite(float(v)) for k,v in r.items() if k!='method')
            if m in ['B3','B4'] and int(r['zero_failure_rollout']):assert float(r['failure_advantage_mean_abs'])==0
        assert int(rows[-1]['executed_steps'])==record['executed_steps']<=record['allocated_steps']
        assert record['allocated_steps']==config['updates']*128*config['environments']
        vectors=check_vectors(output/f'vectors-{m}-seed{s}.npz',rows)
        ev=read(output/f'evaluation-{m}-seed{s}.csv')
        assert len(ev)==len(steps)*2 and {(int(r['step']),float(r['noise'])) for r in ev}=={(t,n) for t in steps for n in [0.,1.]}
        assert all(np.isfinite(float(v)) for r in ev for k,v in r.items() if k!='method')
        snapshots=[]
        for t in steps:
            with np.load(output/f'checkpoints/{m}-seed{s}-step{t}.npz',allow_pickle=False) as raw:
                assert all(np.isfinite(raw[k]).all() for k in raw.files)
                snapshots.append(np.concatenate([raw['log_std'].ravel(),*[raw[k].ravel() for k in raw.files if k.startswith('actor.')]]).astype(np.float64))
        assert np.allclose(vectors['delta'].sum(0),snapshots[-1]-snapshots[0],rtol=2e-4,atol=1e-5)
        assert np.isclose(np.linalg.norm(snapshots[-1]-snapshots[0]),record['actor_change_l2'],rtol=1e-4,atol=1e-5)
    return dict(complete=True,conditions=len(conditions),updates_per_condition=config['updates'],actual_device=run['device'],
                executed_steps=sum(r['executed_steps'] for r in conditions),adam_deltas_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    print(json.dumps(verify(p.parse_args().input)))
