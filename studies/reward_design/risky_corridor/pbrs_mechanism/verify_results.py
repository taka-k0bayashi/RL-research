"""Verify complete path coverage, shared-control provenance and oracle cancellation."""
import argparse,json,re
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import ROOT,HERE,history
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows,actor
from studies.reward_design.risky_corridor.sparse_shaping.verify_results import verify as old_verify


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config'];rec=json.loads((folder/'condition.json').read_text())
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    vectors=np.load(folder/'vectors.npz',allow_pickle=False)
    for name in vectors.files:assert np.isfinite(vectors[name]).all(),name
    if run['mode']=='panel':
        assert rec['branches']==6 and sha(ROOT/rec['source'])==rec['source_sha256']
        np.testing.assert_array_equal(vectors['deltas'][0],vectors['deltas'][5])
        assert np.max(np.abs(vectors['gradients'][5,1]))==0
        data=rows(folder/'gradients.csv');assert {r['method'] for r in data}=={f'P{i}' for i in range(6)}
        ev=rows(folder/'one_update.csv');assert rec['after_steps']==sum(int(r['executed_steps']) for r in ev)
        assert rec['after_failures']==sum(int(r['failures']) for r in ev)
        return dict(complete=True,branches=6,oracle_delta_matches_no_auxiliary=True,experience_verified=True)
    ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');startup=json.loads((folder/'startup.json').read_text())
    assert startup['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and startup['parallelism']==128
    assert startup['actor_optimizer_states']==startup['critic_optimizer_states']==0
    assert len(ds)==rec['updates']==cfg.get('trial_updates',160)
    delta=vectors['deltas'].astype(np.float64);episode=vectors['episode_totals'];assert np.abs(episode[:,:,1]).max()<2e-6
    assert ((episode[:,:,0]==0)|(episode[:,:,0]==1)).all() and (episode[:,:,0]+episode[:,:,2]<=1).all()
    np.testing.assert_allclose(delta.sum(0),actor(folder/f"checkpoints/step{rec['updates']}.npz").astype(np.float64)-actor(folder/'checkpoints/step0.npz').astype(np.float64),atol=4e-6,rtol=1e-4)
    assert np.linalg.norm(delta)>0 and sha(folder/f"checkpoints/step{rec['updates']}.npz")==rec['final_sha256']
    for name in ['main_steps','main_failures','main_successes']:assert rec[name]==sum(int(r[name]) for r in ds)
    assert rec['main_successes']==int(episode[:,:,0].sum()) and rec['main_failures']==int(episode[:,:,2].sum())
    assert rec['audit_steps']==sum(int(r['executed_steps']) for r in ev) and rec['audit_failures']==sum(int(r['failure_count']) for r in ev)
    for r in ds:
        assert float(r['alpha'])==(2. if int(r['step'])<=120 else 0.)
        assert float(r['auxiliary_target_lambda'])==.95
        assert float(r['auxiliary_lambda'])==(1. if rec['method'] in ['P2','P4'] else .95)
        if rec['method']=='P5':assert float(r['raw_auxiliary_max'])<2e-6 and float(r['auxiliary_signal_std'])==0
    if rec['method']=='P5':
        for step in [0,20,40,60,80,100,120,140,160]:
            if step<=rec['updates'] and (folder/f'checkpoints/step{step}.npz').exists():
                for name in ['actor','critic']:
                    with np.load(folder/f'checkpoints/step{step}.npz',allow_pickle=False) as a,np.load(history('P0',rec['seed'])/f'checkpoints/step{step}.npz',allow_pickle=False) as b:
                        for field in a.files:
                            if field=='log_std' or field.startswith(name+'.'):np.testing.assert_array_equal(a[field],b[field])
    return dict(complete=True,actual_device='cuda:0',deltas_verified=True,experience_verified=True)


def suite(source,report):
    assert {f.name for f in (source/'paths').iterdir()}=={f'P{i}-seed{s}' for i in range(2,6) for s in range(30,35)}
    assert {f.name for f in (source/'panels').iterdir()}=={f'seed{s}-step{t}' for s in range(30,35) for t in [0,20,120]}
    for s in range(30,35):
        for method in ['P0','P1']:assert old_verify(history(method,s))['complete']
    for folder in (source/'paths').iterdir():
        assert verify(folder)['complete'];rec=json.loads((folder/'condition.json').read_text());assert rec['updates']==160
    for folder in (source/'panels').iterdir():assert verify(folder)['complete']
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert len(rows(report/'experience.csv'))==30 and len(rows(report/'panel_gradients.csv'))==90
    for target in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):
        if '://' not in target:assert (report/target).is_file(),target
    assert all(f.stat().st_size<2000000 for f in report.iterdir()) and sum(f.stat().st_size for f in report.iterdir())<5000000
    return dict(complete=True,new_paths=20,reused_paths=10,comparisons=30,panels=15,panel_branches=90,actual_device='cuda:0',all_requested_applicable_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args();print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
