"""Coverage, actual updates, decision schedules, experience and table recomputation."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.pbrs_horizon.run_experiment import ROOT,HERE,specifications,key,legacy
from studies.reward_design.risky_corridor.pbrs_horizon.learner import remove_now
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows,actor
from studies.reward_design.risky_corridor.pbrs_control.verify_results import verify as verify_old


def verify(folder):
    run=json.loads((folder/'run.json').read_text()); cfg=run['config']; rec=json.loads((folder/'condition.json').read_text()); spec=rec['spec']
    for name,digest in run['inputs'].items():
        assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():
        assert sha(folder/name)==digest,name
    startup=json.loads((folder/'startup.json').read_text())
    assert startup['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and startup['parallelism']==128
    assert startup['optimizer_state_counts']==[0,0,0] and rec['from_step']==0
    ds=rows(folder/'diagnostics.csv'); ev=rows(folder/'evaluation.csv')
    assert [int(d['step']) for d in ds]==list(range(1,rec['to_step']+1))
    assert len(ds)==rec['executed_updates']
    v=np.load(folder/'vectors.npz',allow_pickle=False)
    delta=v['deltas'].astype(np.float64); gradient=v['gradients'].astype(np.float64); episode=v['episode_totals']
    assert np.isfinite(delta).all() and np.isfinite(gradient).all() and np.isfinite(episode).all()
    assert ((episode[:,:,0]==0)|(episode[:,:,0]==1)).all() and (episode[:,:,0]+episode[:,:,2]<=1).all()
    assert abs(episode[:,:,1]).max()<2e-6
    np.testing.assert_allclose(delta.sum(0),actor(folder/f"checkpoints/step{rec['to_step']}.npz").astype(np.float64)-actor(folder/'checkpoints/step0.npz').astype(np.float64),atol=5e-6,rtol=1e-4)
    assert np.linalg.norm(delta)>0 and rec['final_sha256']==sha(folder/f"checkpoints/step{rec['to_step']}.npz")
    for k in ['main_steps','main_failures','main_successes']:
        assert rec[k]==sum(int(d[k]) for d in ds)
    assert rec['main_failures']==int(episode[:,:,2].sum()) and rec['main_successes']==int(episode[:,:,0].sum())
    assert rec['audit_steps']==sum(int(d['executed_steps']) for d in ev) and rec['audit_failures']==sum(int(d['failure_count']) for d in ev)
    select=rows(folder/'decisions.csv') if (folder/'decisions.csv').exists() else []
    for field,name in [('decision_episodes','episodes'),('decision_steps','executed_steps'),('decision_failures','failure_count')]:
        assert rec[field]==sum(int(d[name]) for d in select)
    switch=None
    if spec['method']=='D1' and rec['to_step']>40:
        switch=40
    if spec['method'] in ['D0','D1']:
        assert not select
    else:
        expected=list(range(cfg['decision_interval'],rec['to_step'],cfg['decision_interval']))
        if rec['switch_step'] is not None:
            expected=[n for n in expected if n<=rec['switch_step']]
        assert [int(d['completed_updates']) for d in select]==expected
        for d in select:
            t=int(d['completed_updates'])
            assert int(d['episodes'])==cfg['decision_environments']
            assert int(d['evaluation_seed'])==29000000+spec['seed']*1000+t
            ratio=float(ds[t]['gradient_ratio'])
            np.testing.assert_allclose(ratio,float(d['gradient_ratio']),atol=0,rtol=0)
            verdict=remove_now(spec['method'],t,float(d['success']),ratio,cfg)
            assert verdict==(d['remove']=='True')
            if verdict:
                assert switch is None
                switch=t
    assert switch==rec['switch_step']
    for i,d in enumerate(ds):
        assert float(d['auxiliary_lambda'])==spec['auxiliary_lambda']
        assert float(d['auxiliary_target_lambda'])==cfg['auxiliary_target_lambda']==.95
        expected=0. if switch is not None and int(d['step'])>switch else 2.
        assert float(d['alpha'])==expected
        np.testing.assert_allclose(gradient[i,0]@delta[i],float(d['goal_dot_delta']),atol=1e-6,rtol=1e-4)
        np.testing.assert_allclose(gradient[i,1]@delta[i],float(d['aux_dot_delta']),atol=1e-6,rtol=1e-4)
    if spec['zero_value']:
        with np.load(folder/f"checkpoints/step{rec['to_step']}.npz") as a:
            for name in ['auxiliary_critic.4.weight','auxiliary_critic.4.bias']:
                assert np.count_nonzero(a[name])==0
    return dict(complete=True,actual_device='cuda:0',deltas_verified=True,experience_verified=True,schedule_verified=True)


def verify_reused(spec):
    folder=legacy(spec); proof=verify_old(folder); assert proof['complete']
    cfg=json.loads((folder/'run.json').read_text())['config']
    for k,v in dict(total_updates=160,evaluation_environments=5000,environments=128,gae_lambda=.95,auxiliary_target_lambda=.95,learning_rate=.0003).items():
        assert cfg[k]==v,(k,cfg[k],v)
    rec=json.loads((folder/'condition.json').read_text())
    assert rec['spec']['alpha']==2. and rec['spec']['cutoff']==160 and rec['spec']['schedule']=='constant'
    assert rec['spec']['lr_multiplier']==(0. if spec['zero_value'] else 1.)
    assert rec['to_step']==160
    return dict(complete=True,reused=True,source=str(folder))


def suite(source,report):
    specs=specifications(); assert len(specs)==80
    assert {p.name for p in (source/'paths').iterdir()}=={key(s) for s in specs}
    count=0
    for spec in specs:
        folder=source/'paths'/key(spec); run=json.loads((folder/'run.json').read_text()); rec=json.loads((folder/'condition.json').read_text())
        assert rec['spec']==spec and rec['to_step']==160 and 'trial_updates' not in run['config']
        assert run['config']['evaluation_environments']==5000 and run['config']['decision_environments']==512
        proof=json.loads((folder/'verification.json').read_text())
        assert proof['complete'] and proof['deltas_verified'] and proof['schedule_verified'] and proof['experience_verified']
        for name,digest in run['inputs'].items():
            assert sha(ROOT/name)==digest
        for name,digest in json.loads((folder/'manifest.json').read_text()).items():
            assert sha(folder/name)==digest
        count+=rec['executed_updates']
    assert count==12800
    for spec in specifications(True):
        if spec['reused']:
            assert verify_reused(spec)['complete']
    for name,digest in json.loads((report/'manifest.json').read_text()).items():
        assert sha(report/name)==digest
    from studies.reward_design.risky_corridor.pbrs_horizon.analyze_results import build_tables
    tables,provenance=build_tables(source)
    for name,expected in tables.items():
        actual=rows(report/f'{name}.csv'); assert len(actual)==len(expected),(name,len(actual),len(expected))
        for a,b in zip(actual,expected):
            assert a=={k:str(v) for k,v in b.items()},(name,a,b)
    assert json.loads((report/'provenance.json').read_text())==provenance
    assert len(tables['learning_metrics'])==90 and len(tables['summary'])==18
    for target in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):
        if '://' not in target:
            assert (report/target).is_file(),target
    assert all(p.stat().st_size<2000000 for p in report.iterdir()) and sum(p.stat().st_size for p in report.iterdir())<5000000
    return dict(complete=True,new_unique_paths=80,reused_paths=10,executed_updates=count,actual_device='cuda:0',all_requested_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--suite',action='store_true'); p.add_argument('--report',type=Path,default=HERE/'results')
    a=p.parse_args(); print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
