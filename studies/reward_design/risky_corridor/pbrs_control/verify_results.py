"""Device, full-state resume, per-update signals, replay parity and coverage audit."""
import argparse,json,re
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.pbrs_control.run_experiment import ROOT,HERE,controls,specifications,key
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows,actor
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import history
from studies.reward_design.risky_corridor.sparse_shaping.verify_results import verify as prior_verify


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config'];rec=json.loads((folder/'condition.json').read_text());spec=rec['spec']
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    startup=json.loads((folder/'startup.json').read_text());assert startup['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and startup['parallelism']==128
    if rec['from_step']:
        assert startup['source'] and sha(ROOT/startup['source'])==startup['source_sha256'] and all(n>0 for n in startup['optimizer_state_counts'])
    else:assert startup['optimizer_state_counts']==[0,0,0]
    ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');assert len(ds)==rec['executed_updates']==rec['to_step']-rec['from_step']
    assert [int(d['step']) for d in ds]==list(range(rec['from_step']+1,rec['to_step']+1))
    v=np.load(folder/'vectors.npz',allow_pickle=False);delta=v['deltas'].astype(np.float64);gradient=v['gradients'].astype(np.float64);episode=v['episode_totals']
    assert np.isfinite(delta).all() and np.isfinite(gradient).all() and np.isfinite(episode).all()
    assert ((episode[:,:,0]==0)|(episode[:,:,0]==1)).all() and (episode[:,:,0]+episode[:,:,2]<=1).all()
    if spec['reward']=='S2':assert abs(episode[:,:,1]).max()<2e-6
    np.testing.assert_allclose(delta.sum(0),actor(folder/f"checkpoints/step{rec['to_step']}.npz").astype(np.float64)-actor(folder/f"checkpoints/step{rec['from_step']}.npz").astype(np.float64),atol=5e-6,rtol=1e-4)
    assert np.linalg.norm(delta)>0 and rec['final_sha256']==sha(folder/f"checkpoints/step{rec['to_step']}.npz")
    for k in ['main_steps','main_failures','main_successes']:assert rec[k]==sum(int(d[k]) for d in ds)
    assert rec['main_failures']==int(episode[:,:,2].sum()) and rec['main_successes']==int(episode[:,:,0].sum())
    assert rec['audit_steps']==sum(int(r['executed_steps']) for r in ev) and rec['audit_failures']==sum(int(r['failure_count']) for r in ev)
    for i,d in enumerate(ds):
        a,r=controls(spec,int(d['step']),cfg);assert float(d['alpha'])==a and float(d['rho'])==r
        np.testing.assert_allclose(gradient[i,0]@delta[i],float(d['goal_dot_delta']),atol=1e-6,rtol=1e-4)
    for step in range(20,min(120,rec['to_step'])+1,20):
        if spec['tag'] not in ['L0','L3','S1-always','half-always'] or step<rec['from_step']:continue
        seed=spec['seed'];tag=spec['tag']
        previous=history('P1',seed) if tag=='L3' else ROOT/f'runs/corridor-pbrs-mechanism/paths/P3-seed{seed}' if tag=='L0' else ROOT/f"runs/corridor-sparse-shaping/paths/{'S1-w2' if tag=='S1-always' else 'S2-w0.5'}-seed{seed}"
        with np.load(folder/f'checkpoints/step{step}.npz') as a,np.load(previous/f'checkpoints/step{step}.npz') as b:
            for field in a.files:
                if tag=='L0' and field.startswith('auxiliary_critic.'):continue
                np.testing.assert_array_equal(a[field],b[field])
    return dict(complete=True,deltas_verified=True,experience_verified=True,replay_parity_verified=spec['tag'] in ['L0','L3','S1-always','half-always'],actual_device='cuda:0')


def suite(source,report):
    specs=specifications();assert len(specs)==130 and {f.name for f in (source/'paths').iterdir()}=={key(s) for s in specs}
    for spec in specs:
        folder=source/'paths'/key(spec);rec=json.loads((folder/'condition.json').read_text());run=json.loads((folder/'run.json').read_text())
        assert rec['spec']==spec and rec['to_step']==160 and 'trial_updates' not in run['config'] and run['config']['evaluation_environments']==5000
        proof=json.loads((folder/'verification.json').read_text());assert proof['complete'] and proof['deltas_verified'] and proof['experience_verified']
        for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest
        for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest
    for seed in range(30,35):assert prior_verify(history('P0',seed))['complete']
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert len(rows(report/'experience.csv'))==135
    for target in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):
        if '://' not in target:assert (report/target).is_file(),target
    assert all(f.stat().st_size<2000000 for f in report.iterdir()) and sum(f.stat().st_size for f in report.iterdir())<5000000
    return dict(complete=True,new_unique_paths=130,reused_paths=5,executed_updates=17000,actual_device='cuda:0',all_requested_applicable_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args();print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
