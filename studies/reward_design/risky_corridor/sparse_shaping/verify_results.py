"""Verify terminal-corrected returns, actual updates, source hashes and experience."""
import argparse,json,re
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.sparse_shaping.run_experiment import HERE,ROOT,specifications,key
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows,actor


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config']
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    if run['mode']=='feasibility':
        values=rows(folder/'feasibility.csv');assert len(values)==15
        feasible=any(all(float(r['success'])>=.8 for r in values if float(r['controller_speed'])==v) for v in [4.5,5.,6.])
        assert feasible==json.loads((folder/'admission.json').read_text())['feasible']
        return dict(complete=True,feasible=feasible)
    rec=json.loads((folder/'condition.json').read_text());ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv')
    startup=json.loads((folder/'startup.json').read_text());assert startup['actual_device']=='cuda:0' and startup['allocated_bytes']>0
    assert startup['parallelism']==128 and startup['actor_optimizer_states']==startup['critic_optimizer_states']==0
    assert len(ds)==rec['updates']==cfg.get('trial_updates',160)
    vectors=np.load(folder/'vectors.npz',allow_pickle=False);delta=vectors['deltas'].astype(np.float64);episode=vectors['episode_totals']
    assert np.isfinite(delta).all() and np.isfinite(episode).all()
    assert ((episode[:,:,0]==0)|(episode[:,:,0]==1)).all() and (episode[:,:,0]+episode[:,:,2]<=1).all()
    if rec['method']=='S2':assert np.abs(episode[:,:,1]).max()<2e-6
    if rec['method']=='S0':assert np.abs(episode[:,:,1]).max()==0
    np.testing.assert_allclose(delta.sum(0),actor(folder/f"checkpoints/step{rec['updates']}.npz").astype(np.float64)-actor(folder/'checkpoints/step0.npz').astype(np.float64),atol=4e-6,rtol=1e-4)
    assert np.linalg.norm(delta)>0 and sha(folder/f"checkpoints/step{rec['updates']}.npz")==rec['final_sha256']
    for name in ['main_steps','main_failures','main_successes']:assert rec[name]==sum(int(r[name]) for r in ds)
    assert rec['main_successes']==int(episode[:,:,0].sum()) and rec['main_failures']==int(episode[:,:,2].sum())
    assert rec['audit_steps']==sum(int(r['executed_steps']) for r in ev) and rec['audit_failures']==sum(int(r['failure_count']) for r in ev)
    for r in ds:assert float(r['alpha'])==(rec['initial_weight'] if int(r['step'])<=120 else 0.)
    assert {(int(r['step']),float(r['noise'])) for r in ev if int(r['step'])==rec['updates']}=={(rec['updates'],0.),(rec['updates'],1.)}
    for r in ev:
        assert int(r['episodes'])==cfg['evaluation_environments'] and int(r['success_count'])+int(r['failure_count'])<=int(r['episodes'])
        if rec['method']=='S2':assert float(r['max_auxiliary_residual'])<2e-6
    return dict(complete=True,actual_device='cuda:0',deltas_verified=True,experience_verified=True,pbrs_identity_verified=rec['method']=='S2')


def suite(source,report):
    admission=verify(source/'feasibility')['feasible'];paths=list((source/'paths').iterdir()) if (source/'paths').exists() else []
    expected=specifications() if admission else []
    assert {f.name for f in paths}=={key(s) for s in expected}
    for spec in expected:
        folder=source/'paths'/key(spec);rec=json.loads((folder/'condition.json').read_text());proof=json.loads((folder/'verification.json').read_text())
        assert proof['complete'] and proof['deltas_verified'] and proof['experience_verified']
        assert rec['updates']==160 and rec['method']==spec['method'] and rec['initial_weight']==spec['weight'] and rec['seed']==spec['seed']
        run=json.loads((folder/'run.json').read_text());assert 'trial_updates' not in run['config'] and run['config']['evaluation_environments']==5000
        for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest
        for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    for name in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):
        if '://' not in name:assert (report/name).is_file(),name
    assert len(rows(report/'experience.csv'))==len(expected) if expected else not (report/'experience.csv').exists()
    assert all(f.stat().st_size<2000000 for f in report.iterdir()) and sum(f.stat().st_size for f in report.iterdir())<5000000
    return dict(complete=True,feasible=admission,paths=len(expected),updates=len(expected)*160,actual_device='cuda:0',all_requested_applicable_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
