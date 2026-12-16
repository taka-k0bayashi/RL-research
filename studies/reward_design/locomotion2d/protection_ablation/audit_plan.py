"""Explicit aliases prevent counting the same budget/final checkpoint twice."""
import argparse,json
from pathlib import Path
from studies.reward_design.locomotion2d.performance_protection.audit import run as measured_audit
from .run_experiment import ROOT,RAW,sha,rules


def make_plan(raw):
    rows=[]
    for q in json.loads((raw/'source_selection.json').read_text()):
        if not q['eligible']:continue
        seed=q['seed']
        rows.append(dict(method='R',seed=seed,noise=1.,endpoint='reference',checkpoint=q['checkpoint'],
                         checkpoint_sha256=q['checkpoint_sha256'],update=q['source_updates'],pool=f'R-seed{seed}'))
        for method in rules()['methods']:
            result=json.loads((raw/'paths'/f'{method}-seed{seed}'/'result.json').read_text())
            last=result['ledger'][-1];budget=result['budget_endpoint']
            for endpoint,point in [('final',last),('budget',budget)]:
                alias=endpoint=='budget' and point['checkpoint']==last['checkpoint']
                rows.append(dict(method=method,seed=seed,noise=1.,endpoint=endpoint,checkpoint=point['checkpoint'],
                                 checkpoint_sha256=point['checkpoint_sha256'],update=point['update'],
                                 pool=f"{method}-seed{seed}-{'final' if alias else endpoint}"))
    return rows


def unique_pools(plan):
    result={}
    for row in plan:result.setdefault(row['pool'],row)
    return result


def run_pool(raw,pool,episodes=None):
    plan=json.loads((raw/'audit_map.json').read_text());entry=unique_pools(plan)[pool]
    file=ROOT/entry['checkpoint'];assert sha(file)==entry['checkpoint_sha256']
    spec={k:entry[k] for k in ['method','seed','noise','endpoint']}
    return measured_audit(raw,spec,raw/'audit'/pool,episodes=episodes or rules()['final_episodes'],checkpoint_override=file)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=RAW);p.add_argument('--pool',required=True);a=p.parse_args()
    r=run_pool(a.input,a.pool);print(json.dumps(dict(pool=a.pool,executed_steps=r['executed_steps'],seconds=r['seconds'])))
