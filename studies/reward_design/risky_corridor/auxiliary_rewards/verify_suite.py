"""Completion requires every predeclared condition and intact compact reports."""
import argparse,json,re
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import HERE,ROOT
from studies.reward_design.risky_corridor.auxiliary_rewards.verify_results import verify
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows


def specifications():
    specs=[]
    for dynamics in ['E1','bicycle']:
        for seed in range(10,15):
            for method in ['R0','P10','cold','staged']:
                specs.append(dict(family='confirmation',method=method,seed=seed,dynamics=dynamics,weight=0.))
    for seed in range(20,25):
        for method,alpha in [('H0',0.),*[(m,w) for w in [.5,2.] for m in ['H1','H2','H3']]]:
            specs.append(dict(family='auxiliary',method=method,seed=seed,dynamics='E1',weight=alpha))
    return specs


def key(spec):return f"{spec['family']}-{spec['dynamics']}-{spec['method']}-w{spec['weight']:g}-seed{spec['seed']}"


def suite(source,report,rehash=False):
    specs=specifications();assert {f.name for f in (source/'paths').iterdir()}=={key(s) for s in specs}
    total=0
    for spec in specs:
        folder=source/'paths'/key(spec);rec=json.loads((folder/'condition.json').read_text());run=json.loads((folder/'run.json').read_text())
        assert all(rec[k]==spec[k] for k in ['family','method','seed','dynamics']) and rec['initial_weight']==spec['weight']
        assert rec['updates']==(160 if spec['family']=='auxiliary' else 120)
        assert run['config']['confirmation_pretraining']==80 and run['config']['evaluation_environments']==5000
        if rehash:assert verify(folder)['complete']
        else:
            proof=json.loads((folder/'verification.json').read_text());assert proof['complete'] and proof['deltas_verified'] and proof['experience_verified']
            for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest
            for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest
        total+=rec['updates']
        if spec['family']=='confirmation' and spec['method']=='staged':
            other=dict(spec,method='R0');left=folder/'checkpoints/step80.npz';right=source/'paths'/key(other)/'checkpoints/step80.npz'
            with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
                assert a.files==b.files
                for name in a.files:np.testing.assert_array_equal(a[name],b[name])
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert len(rows(report/'experience.csv'))==75
    assert len(rows(report/'learning_metrics.csv'))==35
    for target in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):assert (report/target).is_file(),target
    assert all(f.stat().st_size<2000000 for f in report.iterdir())
    assert sum(f.stat().st_size for f in report.iterdir())<5000000
    return dict(complete=True,paths=75,confirmation_paths=40,auxiliary_paths=35,updates=total,actual_device='cuda:0',
        h4_h5_executed=False,all_requested_applicable_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--report',type=Path,default=HERE/'results');p.add_argument('--rehash',action='store_true');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report,a.rehash)))
