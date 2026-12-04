"""Verify complete cohorts, source manifests and saved gradient/Adam identities."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.signal_ablation.verify_results import read,check_vectors

ROOT=Path(__file__).resolve().parents[4]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(output):
    run=json.loads((output/'run.json').read_text());cfg=run['config']
    assert run['device']=='cuda:0' and run['cuda_allocated_bytes']>0
    manifest=json.loads((output/'manifest.json').read_text())
    for name,digest in manifest.items():assert sha(output/name)==digest,name
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    if run['mode'] in ['paired','paired-pilot']:
        rows=read(output/'paired_gradients.csv');ev=read(output/'independent_evaluation.csv')
        panels=json.loads((output/'panels.json').read_text())
        seeds=cfg['seeds'][:1] if run['mode']=='paired-pilot' else cfg['seeds']
        expected={(s,src,m,k) for s in seeds for src in ['initial','B1_first_zero','B3_first_zero'] for m in cfg['methods'] for k in cfg['scales']}
        assert len(rows)==len(expected) and {(int(r['seed']),r['source'],r['method'],r['scale']) for r in rows}==expected
        assert len(panels)==len(seeds)*3
        for panel in panels:
            group=[r for r in rows if int(r['seed'])==panel['seed'] and r['source']==panel['source']]
            assert len({r['rollout_sha256'] for r in group})==1
            if panel['source']=='initial':assert all(int(r['failures'])>0 for r in group)
            else:
                assert all(int(r['failures'])==0 for r in group) and panel['preceding_failures']>0
                for r in group:
                    if r['method'] in ['C2','C3','C4','C5']:assert float(r['failure_advantage_mean_abs'])==0
            assert all(r['adam_state']=='fresh_zero_moments' for r in group)
        check_vectors(output/'paired_vectors.npz',rows)
        assert len(ev)==len(expected)*2
        assert {(int(r['seed']),r['source'],r['method'],r['scale'],float(r['noise'])) for r in ev}=={(*e,n) for e in expected for n in [0.,1.]}
        for r in ev:
            assert int(r['evaluation_episodes'])==cfg['paired_evaluation_environments'] and int(r['evaluation_seed'])==int(r['seed'])+60000
            for k in ['progress','failure','stationary','speed','curve_progress']:
                assert np.isfinite(float(r['before_'+k])) and np.isfinite(float(r['after_'+k]))
                assert np.isclose(float(r['after_'+k])-float(r['before_'+k]),float(r['delta_'+k]),atol=1e-8)
        return dict(complete=True,paired_rows=len(rows),evaluation_rows=len(ev),replayed_panels=len(panels)-len(seeds),actual_device=run['device'],adam_deltas_verified=True)
    records=json.loads((output/'conditions.json').read_text())
    expected={(m,k,s) for m in cfg['methods'] for k in cfg['scales'] for s in cfg['seeds']}
    assert len(records)==len(expected) and {(r['method'],r['scale'],r['seed']) for r in records}==expected
    historical=ROOT/'runs/corridor-signal-ablation/train'
    assert sha(historical/'manifest.json')==run['history_manifest_sha256']
    history_manifest=json.loads((historical/'manifest.json').read_text())
    steps=sorted({0,cfg['updates'],*range(cfg['checkpoint_interval'],cfg['updates']+1,cfg['checkpoint_interval'])})
    for rec in records:
        method,scale,seed=rec['method'],rec['scale'],rec['seed']
        folder=ROOT/rec['source_directory'];tag=f"{rec['source_method']}-seed{seed}"
        if rec['reused']:
            assert scale=='dynamic' and method in ['C0','C4']
            assert rec['source_method']=={'C0':'B1','C4':'B3'}[method]
            assert rec['source_manifest_sha256']==run['history_manifest_sha256']
        assert rec['updates']==cfg['updates'] and rec['device']=='cuda:0' and rec['actor_change_l2']>0
        startup=json.loads((folder/f'startup-{tag}.json').read_text())
        assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0 and startup['parallel_environments']==cfg['environments']
        files=[folder/f'diagnostics-{tag}.csv',folder/f'vectors-{tag}.npz',folder/f'evaluation-{tag}.csv',
               *[folder/f'checkpoints/{tag}-step{t}.npz' for t in steps]]
        if rec['reused']:
            for p in files:assert sha(p)==history_manifest[p.relative_to(folder).as_posix()],str(p)
        rows=read(files[0]);ev=read(files[2])
        assert len(rows)==cfg['updates'] and [int(r['step']) for r in rows]==list(range(1,cfg['updates']+1))
        assert all(np.isfinite(float(v)) for r in rows for k,v in r.items() if k not in ['method','scale'])
        for r in rows:
            if scale=='fixed':assert float(r['normalization_scale'])==cfg['fixed_scale']
            if int(r['zero_failure_rollout']) and method in ['C2','C3','C4','C5']:assert float(r['failure_advantage_mean_abs'])==0
        assert int(rows[-1]['executed_steps'])==rec['executed_steps']<=rec['allocated_steps']==cfg['updates']*128*cfg['environments']
        values=check_vectors(files[1],rows)
        assert len(ev)==len(steps)*2 and {(int(r['step']),float(r['noise'])) for r in ev}=={(t,n) for t in steps for n in [0.,1.]}
        assert all(np.isfinite(float(v)) for r in ev for k,v in r.items() if k not in ['method','scale'])
        snapshots=[]
        for p in files[3:]:
            with np.load(p,allow_pickle=False) as raw:
                assert all(np.isfinite(raw[k]).all() for k in raw.files)
                snapshots.append(np.concatenate([raw['log_std'].ravel(),*[raw[k].ravel() for k in raw.files if k.startswith('actor.')]]).astype(float))
        assert np.allclose(values['delta'].sum(0),snapshots[-1]-snapshots[0],rtol=2e-4,atol=1e-5)
        assert np.isclose(np.linalg.norm(snapshots[-1]-snapshots[0]),rec['actor_change_l2'],rtol=1e-4,atol=1e-5)
    reused=sum(r['reused'] for r in records)
    return dict(complete=True,conditions=len(records),new_conditions=len(records)-reused,reused_conditions=reused,
        updates_per_condition=cfg['updates'],actual_device=run['device'],adam_deltas_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    print(json.dumps(verify(p.parse_args().input)))
