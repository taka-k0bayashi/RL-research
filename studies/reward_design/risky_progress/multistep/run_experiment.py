"""Exact multi-step MDP comparison with post-outcome progress conditioning."""
import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl_lab.algorithms.risky_progress_learning import select_direction
from rl_lab.envs.risky_progress_mdp import enumerate_mdp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def verify(output, updates):
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    with (output / 'data/summary.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 20 and {(r['policy_type'], r['method']) for r in rows} == {(f'P{p}',m) for p in range(4) for m in 'ABCDE'}
    for r in rows:
        assert int(r['updates']) == updates
        assert np.isfinite([float(r[k]) for k in ('final_objective', 'final_skill', 'final_failure_rate')]).all()
        assert abs(float(r['final_failure_rate'])-4*float(r['final_objective'])*(1-float(r['final_skill']))) < 1e-12
        if r['policy_type'] == 'P3':
            assert float(r['final_b']) == 0.
    with gzip.open(output / 'data/learning.csv.gz', 'rt') as file:
        curves = list(csv.DictReader(file))
    for row in rows:
        chosen = [r for r in curves if (r['policy_type'],r['method']) == (row['policy_type'],row['method'])]
        assert int(chosen[0]['step']) == 0 and int(chosen[-1]['step']) == updates
        assert float(chosen[-1]['objective']) == float(row['final_objective'])
    return dict(complete=True, conditions=20, updates_per_condition=updates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE)
    p.add_argument('--updates', type=int, default=5000)
    p.add_argument('--stride', type=int, default=25)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output,args.updates)) ); return
    out = args.output
    if (out / 'data/summary.csv').exists():
        raise FileExistsError('Fresh output required')
    for sub in ('data', 'figures'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    labels = [(p,m) for p in range(4) for m in 'ABCDE']
    ptype = np.array([p for p,_ in labels]); methods = np.array([m for _,m in labels])
    coupling = np.array([0.,1.,3.,3.])[ptype]; frozen = ptype == 3
    theta = np.zeros((20,2)); gmin = np.ones(20); cmax = np.zeros(20)
    first = np.full(20,-1); last_bad = first.copy(); rows=[]
    started=time.perf_counter()
    for step in range(args.updates+1):
        state = enumerate_mdp(theta,coupling,frozen)
        g,c = state['objective'],state['failure_rate']
        good = (g >= .95)&(c <= .10)
        first[(first<0)&good]=step; last_bad[~good]=step
        gmin=np.minimum(gmin,g);cmax=np.maximum(cmax,c)
        direction=select_direction(state,methods,5.)
        if step%args.stride==0 or step==args.updates:
            for i,(p,m) in enumerate(labels):
                rows.append(dict(policy_type=f'P{p}',method=m,step=step,theta_a=float(theta[i,0]),theta_b=float(theta[i,1]),
                    objective=float(g[i]),skill=float(state['skill'][i]),failure_rate=float(c[i]),
                    gradient_dot=float(state['gg'][i]@state['ge'][i]),
                    gradient_dot_corrected=float(state['gg'][i]@state['gc'][i]),
                    de_difference=float(np.linalg.norm(select_direction(state,np.full(20,'D'),5.)[i]-select_direction(state,np.full(20,'E'),5.)[i]))))
        if step<args.updates:
            theta+=.1*direction
            assert np.isfinite(theta).all()
    summary=[dict(policy_type=f'P{p}',method=m,updates=args.updates,final_objective=float(g[i]),final_skill=float(state['skill'][i]),
        final_failure_rate=float(c[i]),objective_min=float(gmin[i]),failure_max=float(cmax[i]),
        first_success=int(first[i]) if first[i]>=0 else None,
        maintained_success_from=int(last_bad[i]+1) if good[i] else None,final_success=bool(good[i]),
        final_a=float(theta[i,0]),final_b=float(theta[i,1])) for i,(p,m) in enumerate(labels)]
    for path,values in [(out/'data/learning.csv.gz',rows),(out/'data/summary.csv',summary)]:
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'wt',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    fig,axes=plt.subplots(4,3,figsize=(13,12))
    for p in range(4):
        for j,key in enumerate(('objective','skill','failure_rate')):
            for m in 'ABCDE':
                chosen=[r for r in rows if r['policy_type']==f'P{p}' and r['method']==m]
                axes[p,j].plot([r['step'] for r in chosen],[r[key] for r in chosen],label=m)
            axes[p,j].set_title(f'P{p} / {key}');axes[p,j].grid(alpha=.2)
    axes[0,0].legend(ncol=5);fig.tight_layout();fig.savefig(out/'figures/learning.png',dpi=140);plt.close(fig)
    sources=[Path(__file__).resolve(), ROOT/'lab/src/rl_lab/envs/risky_progress_mdp.py', ROOT/'lab/src/rl_lab/algorithms/risky_progress_learning.py']
    json_write(out/'data/run.json',dict(device='CPU NumPy (non-NN)',parallelism=1,elapsed_seconds=time.perf_counter()-started,
        horizon=4,updates=args.updates,learning_rate=.1,penalty=5.,success_objective=.95,success_failure=.10,
        conditioning='realized cumulative progress after absorption; not a pre-action baseline',
        exact_method='Dynamic program over alive/dead, cumulative progress, probability-weighted trajectory score',
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    json_write(out/'manifest.json',dict(complete=True,sha256={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data','figures') for p in (out/folder).rglob('*') if p.is_file()}))
    print(json.dumps({**verify(out,args.updates),'elapsed_seconds':time.perf_counter()-started}))


if __name__=='__main__':
    main()
