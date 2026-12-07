"""Numerical verification of E1 references, independent beta and actual updates."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.signal_ablation.verify_results import read
from studies.reward_design.risky_corridor.e1_baselines.gradient_audit import suppression_gate

ROOT=Path(__file__).resolve().parents[4]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def beta_from_pairs(pairs):
    y0=pairs[:,0];d=pairs[:,1]-y0;x=y0-y0.mean(0);d=d-d.mean(0)
    denominator=np.square(d).sum()
    return float(np.clip(-(x*d).sum()/denominator,0,1)) if denominator>1e-16 else 0.


def check_vectors(path,rows,penalty):
    with np.load(path,allow_pickle=False) as raw:values={k:raw[k].astype(float) for k in raw.files}
    assert set(values)=={'delta','goal','failure','residual','mc_goal'}
    assert all(v.shape==values['delta'].shape and np.isfinite(v).all() for v in values.values())
    assert values['delta'].shape[0]==len(rows)
    for i,row in enumerate(rows):
        delta=values['delta'][i]
        for k,name,w in [('goal','goal_dot_delta',1.),('failure','weighted_failure_dot_delta',penalty),('residual','value_residual_dot_delta',1.),('mc_goal','mc_goal_dot_delta',1.)]:
            assert np.isclose(values[k][i]@delta*w,float(row[name]),rtol=2e-4,atol=1e-6),(i,name)
        assert np.isclose((values['goal'][i]+penalty*values['failure'][i]+values['residual'][i])@delta,float(row['total_surrogate_dot_delta']),rtol=2e-4,atol=1e-6)
        assert np.isclose(np.linalg.norm(delta),float(row['actor_delta_norm']),rtol=1e-4,atol=1e-6)
    return values


def verify(output):
    run=json.loads((output/'run.json').read_text());cfg=run['config'];pilot=run['mode']=='pilot'
    assert run['device']=='cuda:0' and run['cuda_allocated_bytes']>0
    for name,digest in json.loads((output/'manifest.json').read_text()).items():assert sha(output/name)==digest,name
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    result=dict(complete=True,actual_device='cuda:0')
    if run['mode'] in ['pilot','diagnostics']:
        folder=output/'diagnostics';panels=json.loads((folder/'panels.json').read_text());rows=read(folder/'gradient_summary.csv')
        assert len(panels)==(1 if pilot else 6) and len(rows)==len(panels)*6
        gate=json.loads((folder/'gate.json').read_text());gates=[]
        for panel in panels:
            assert panel['device']=='cuda:0' and panel['cuda_allocated_bytes']>0
            with np.load(folder/panel['panel']/'gradients.npz',allow_pickle=False) as raw:
                refs,est,pairs=raw['references'],raw['estimates'],raw['calibration']
                assert refs.shape[:2]==(cfg['reference_replicates'],2) and est.shape==(cfg['estimator_batches'],8,refs.shape[2])
                assert pairs.shape[:2]==(cfg['diagnostic_calibration_batches'],2)
                assert np.isfinite(refs).all() and np.isfinite(est).all() and np.isfinite(pairs).all()
                beta=beta_from_pairs(pairs);assert np.isclose(beta,panel['beta'],atol=1e-6)
                expected=suppression_gate(refs);gates.append(expected['suppression_confirmed'])
                actual=next(g for g in gate['panels'] if g['panel']==panel['panel'])
                assert actual['suppression_confirmed']==expected['suppression_confirmed']
                assert np.isclose(actual['reference_cross_dot'],expected['reference_cross_dot'])
                mean=refs.mean(0);gG,gF=mean
                for i,m in enumerate(['M0','M1','M2','M3','M4','M5']):
                    row=next(r for r in rows if r['panel']==panel['panel'] and r['method']==m)
                    samples=est[:,i];avg=samples.mean(0);var=np.square(samples-avg).sum()/(len(samples)-1)
                    assert np.isclose(float(row['variance']),var,rtol=1e-8,atol=1e-10)
                    assert np.isclose(float(row['estimated_bias_norm']),np.linalg.norm(avg-gF),rtol=1e-8,atol=1e-10)
                    assert np.isclose(float(row['reference_goal_dot_combined']),gG@(gG-20*gF))
                    if m=='M4':assert np.isclose(float(row['beta']),beta,atol=1e-6)
        assert gate['conditional_comparison_authorized']==any(gates)
        updates=read(folder/'updates.csv');ev=read(folder/'independent_evaluation.csv')
        assert len(updates)==len(panels)*6 and len(ev)==len(panels)*12
        update_vectors=check_vectors(folder/'update_vectors.npz',updates,20.)
        for panel in panels:
            with np.load(folder/panel['panel']/'gradients.npz',allow_pickle=False) as raw:
                reference=raw['references'].mean(0)
            for i,row in enumerate(updates):
                if row['panel']!=panel['panel']:continue
                delta=update_vectors['delta'][i]
                assert np.isclose(reference[0]@delta,float(row['reference_goal_dot_adam']),rtol=1e-5,atol=1e-7)
                assert np.isclose((reference[0]-20*reference[1])@delta,float(row['reference_combined_dot_adam']),rtol=1e-5,atol=1e-7)
        assert all(r['adam_state']=='fresh_zero_moments' for r in updates)
        assert all(int(r['episodes'])==cfg['evaluation_environments'] for r in ev)
        result.update(panels=len(panels),gradient_rows=len(rows),independent_evaluation_rows=len(ev),
            reference_replicates=cfg['reference_replicates'],reference_episodes=cfg['reference_episodes'],estimator_batches=cfg['estimator_batches'],
            conditional_comparison_authorized=any(gates),gradient_statistics_verified=True,adam_deltas_verified=True)
    if run['mode'] in ['pilot','baselines','conditional']:
        records=json.loads((output/'conditions.json').read_text())
        if pilot:expected={(m,20.,0) for m in ['M0','M1','M2','M3','M4','M5','U','Q','P']}
        elif run['mode']=='baselines':expected={(m,20.,s) for m in ['M0','M1','M2','M3','M4','M5'] for s in cfg['seeds']}
        else:expected={(m,w,s) for m in ['U','Q','P'] for w in cfg['penalties'] for s in cfg['seeds']}
        assert len(records)==len(expected) and {(r['method'],r['penalty'],r['seed']) for r in records}==expected
        steps=sorted({0,cfg['updates'],*range(cfg['checkpoint_interval'],cfg['updates']+1,cfg['checkpoint_interval'])})
        for rec in records:
            folder=ROOT/rec['source_directory'];prefix=f"{rec['source_method']}-seed{rec['seed']}"
            assert rec['updates']==cfg['updates'] and rec['device']=='cuda:0' and rec['actor_change_l2']>0
            rows=read(folder/f'diagnostics-{prefix}.csv');assert len(rows)==cfg['updates']
            assert [int(r['step']) for r in rows]==list(range(1,cfg['updates']+1))
            assert all(np.isfinite(float(v)) for r in rows for k,v in r.items() if k not in ['method','arm'])
            values=check_vectors(folder/f'vectors-{prefix}.npz',rows,rec['penalty'])
            if rec['method']=='M4':
                with np.load(folder/f'calibration-{prefix}.npz',allow_pickle=False) as raw:
                    assert raw['pairs'].shape[:3]==(cfg['updates'],cfg['training_calibration_batches'],2)
                    for i,row in enumerate(rows):assert np.isclose(float(row['beta']),beta_from_pairs(raw['pairs'][i]),atol=1e-6)
                assert rec['calibration_episodes']==cfg['updates']*cfg['training_calibration_batches']*cfg['calibration_batch']
                for key in ['calibration_executed_steps','calibration_allocated_steps','calibration_episodes','calibration_failures']:
                    assert rec[key]==sum(int(row[key]) for row in rows)
                assert rec['total_executed_steps']==rec['executed_steps']+rec['calibration_executed_steps']
            else:assert rec['calibration_episodes']==0
            ev=read(output/rec['evaluation_file']);assert len(ev)==len(steps)*2
            assert {(int(r['step']),float(r['noise'])) for r in ev}=={(t,n) for t in steps for n in [0.,1.]}
            assert all(int(r['episodes'])==cfg['evaluation_environments'] for r in ev)
            snapshots=[]
            for t in steps:
                p=folder/f'checkpoints/{prefix}-step{t}.npz'
                with np.load(p,allow_pickle=False) as raw:
                    assert all(np.isfinite(raw[k]).all() for k in raw.files)
                    snapshots.append(np.concatenate([raw['log_std'].ravel(),*[raw[k].ravel() for k in raw.files if k.startswith('actor.')]]).astype(float))
                if rec['reused']:
                    original=json.loads((folder/'manifest.json').read_text());assert sha(p)==original[p.relative_to(folder).as_posix()]
            assert np.allclose(values['delta'].sum(0),snapshots[-1]-snapshots[0],rtol=2e-4,atol=1e-5)
            if not rec['reused']:
                startup=json.loads((output/f'startup-{rec["tag"]}.json').read_text())
                assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0 and startup['parallel_environments']==cfg['environments']
            assert int(rows[-1]['executed_steps'])==rec['executed_steps']<=rec['allocated_steps']
        reused=sum(r['reused'] for r in records)
        result.update(conditions=len(records),new_conditions=len(records)-reused,reused_conditions=reused,updates_per_condition=cfg['updates'],adam_deltas_verified=True,
            calibration_experience_verified=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    print(json.dumps(verify(p.parse_args().input)))
