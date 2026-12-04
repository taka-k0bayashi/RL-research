"""Verify counts and independently recalculate gradient-error and Adam evidence."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.signal_ablation.verify_results import read,check_vectors

ROOT=Path(__file__).resolve().parents[4]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(output):
    run=json.loads((output/'run.json').read_text());cfg=run['config'];pilot=run['mode']=='pilot'
    assert run['device']=='cuda:0' and run['cuda_allocated_bytes']>0
    for name,digest in json.loads((output/'manifest.json').read_text()).items():assert sha(output/name)==digest,name
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    result=dict(complete=True,actual_device='cuda:0')
    if run['mode'] in ['pilot','gradients']:
        folder=output/'gradients';panels=json.loads((folder/'panels.json').read_text());rows=read(folder/'summary.csv')
        assert len(panels)==(1 if pilot else 7) and len(rows)==len(panels)*6
        for panel in panels:
            assert panel['actual_device']=='cuda:0' and panel['cuda_allocated_bytes']>0
            with np.load(folder/panel['panel']/'gradients.npz',allow_pickle=False) as raw:
                refs,est=raw['references'],raw['estimates'];failures=raw['reference_failures']
                assert refs.shape[0]==cfg['reference_replicates'] and est.shape==(cfg['estimator_batches'],6,refs.shape[1])
                assert np.isfinite(refs).all() and np.isfinite(est).all()
                ref=refs.mean(0);r=len(refs);se=np.sqrt(np.square(refs-ref).sum()/(r*(r-1)))
                for i,method in enumerate(['C0','C1','C2','C3','C4','C5']):
                    row=next(row for row in rows if row['panel']==panel['panel'] and row['method']==method)
                    samples=est[:,i];mean=samples.mean(0);variance=np.square(samples-mean).sum()/(len(samples)-1)
                    for key,value in [('reference_norm',np.linalg.norm(ref)),('reference_mean_se_norm',se),('variance',variance),('estimated_bias_norm',np.linalg.norm(mean-ref))]:
                        assert np.isclose(float(row[key]),value,rtol=1e-8,atol=1e-10),(panel['panel'],method,key)
                    assert int(row['reference_failures'])==int(failures.sum())
                    assert int(row['reference_episodes_per_replicate'])==cfg['reference_episodes']
        result.update(gradient_panels=len(panels),gradient_rows=len(rows),reference_replicates=cfg['reference_replicates'],
            reference_episodes=cfg['reference_episodes'],estimator_batches=cfg['estimator_batches'],gradient_statistics_verified=True)
    if run['mode'] in ['pilot','feasibility']:
        gate=json.loads((output/'admission.json').read_text());rows=read(output/'feasibility.csv')
        assert gate['feasible'] and gate['sigma']==cfg['disturbance_sigma'] and len(rows)==2*len(cfg['seeds'])
        assert any(all(float(r['progress'])>=35 and float(r['failure'])<=.05 for r in rows if r['controller']==controller)
                   for controller in ['maximum_acceleration','speed4.5'])
        result['feasible']=True
    if run['mode'] in ['pilot','train']:
        records=json.loads((output/'conditions.json').read_text())
        expected={(arm,m,s) for arm in ['E0','E1'] for m in ['R0','PPO','C0','C1','C4','C5'] for s in cfg['seeds']}
        expected|={(arm,'C0',s) for arm in ['actor095_target100','actor100_target095'] for s in cfg['seeds']}
        assert len(records)==len(expected) and {(r['arm'],r['method'],r['seed']) for r in records}==expected
        steps=sorted({0,cfg['updates'],*range(cfg['checkpoint_interval'],cfg['updates']+1,cfg['checkpoint_interval'])})
        for rec in records:
            folder=ROOT/rec['source_directory'];prefix=f"{rec['source_method']}-seed{rec['seed']}"
            if rec['reused']:
                assert rec['arm']=='E0' and rec['method'] in ['C0','C1','C4','C5']
                original=json.loads((folder/'manifest.json').read_text())
            assert rec['device']=='cuda:0' and rec['updates']==cfg['updates'] and rec['actor_change_l2']>0
            rows=read(folder/f'diagnostics-{prefix}.csv');assert len(rows)==cfg['updates']
            assert [int(r['step']) for r in rows]==list(range(1,cfg['updates']+1))
            assert all(np.isfinite(float(v)) for r in rows for k,v in r.items() if k not in ['method','scale','arm'])
            vectors=check_vectors(folder/f'vectors-{prefix}.npz',rows)
            ev=read(output/rec['evaluation_file']);assert len(ev)==len(steps)*2
            assert {(int(r['step']),float(r['noise'])) for r in ev}=={(t,n) for t in steps for n in [0.,1.]}
            assert all(int(r['episodes'])==cfg['evaluation_environments'] for r in ev)
            snapshots=[]
            for t in steps:
                p=folder/f'checkpoints/{prefix}-step{t}.npz'
                if rec['reused']:assert sha(p)==original[p.relative_to(folder).as_posix()]
                with np.load(p,allow_pickle=False) as raw:
                    assert all(np.isfinite(raw[k]).all() for k in raw.files)
                    snapshots.append(np.concatenate([raw['log_std'].ravel(),*[raw[k].ravel() for k in raw.files if k.startswith('actor.')]]).astype(float))
            assert np.allclose(vectors['delta'].sum(0),snapshots[-1]-snapshots[0],rtol=2e-4,atol=1e-5)
            if rec['reused']:
                for name in [f'diagnostics-{prefix}.csv',f'vectors-{prefix}.npz']:assert sha(folder/name)==original[name]
            else:
                startup=json.loads((output/f'startup-{prefix}.json').read_text())
                assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0 and startup['parallel_environments']==cfg['environments']
            assert int(rows[-1]['executed_steps'])==rec['executed_steps']<=rec['allocated_steps']
        reused=sum(r['reused'] for r in records)
        result.update(conditions=len(records),new_conditions=len(records)-reused,reused_conditions=reused,updates_per_condition=cfg['updates'],adam_deltas_verified=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    print(json.dumps(verify(p.parse_args().input)))
