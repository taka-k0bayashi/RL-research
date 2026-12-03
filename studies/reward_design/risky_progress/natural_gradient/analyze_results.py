"""Verify common KL schedules and derive historical/equivalence comparisons."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rl_lab.algorithms.risky_progress_natural import geometry

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    manifest=json.loads((HERE/'manifest.json').read_text())
    for name,expected in manifest['sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected,name
    rows=read(HERE/'data/learning.csv.gz')
    groups={}
    for row in rows:
        groups.setdefault((row['protocol'],row['policy_type'],row['method']),[]).append(row)
    summary=read(HERE/'data/summary.csv')
    old={(r['policy_type'],r['method']):r for r in read(HERE.parent/'exact_learning/data/summary.csv')}
    historical=[]
    for row in summary:
        if row['protocol']!='fixed_rate' or row['method'] not in 'ABC':
            continue
        mapped={'A':'B','B':'C','C':'D'}[row['method']]
        reference=old[row['policy_type'],mapped]
        difference=max(abs(float(row[k])-float(reference[k])) for k in ('final_objective','final_skill','final_failure_rate','objective_min','failure_max'))
        assert difference<1e-10
        historical.append(dict(policy_type=row['policy_type'],new_method=row['method'],historical_method=mapped,
            max_performance_difference=difference))
    write(HERE/'data/historical_controls.csv',historical)
    equivalence=[]
    for regime in ('fixed_rate','matched_kl'):
        for policy in range(4):
            for reference,method in [('E','F'),('E','G'),('F','G')]:
                left,right=groups[regime,f'P{policy}',reference],groups[regime,f'P{policy}',method]
                coordinate=max(abs(float(a[k])-float(b[k])) for a,b in zip(left,right) for k in ('x','y'))
                performance=max(abs(float(a[k])-float(b[k])) for a,b in zip(left,right) for k in ('objective','skill','failure_rate'))
                if policy<3 or (reference,method)==('F','G'):
                    assert coordinate<1e-7 and performance<1e-10
                equivalence.append(dict(protocol=regime,policy_type=f'P{policy}',reference=reference,compared=method,
                    max_coordinate_difference=coordinate,max_performance_difference=performance))
    write(HERE/'data/method_equivalence.csv',equivalence)
    by_step={}
    for row in rows:
        if row['protocol']=='matched_kl' and row['update_applied']=='True':
            by_step.setdefault(int(row['step']),[]).append(row)
    schedule=[];maximum_span=0.
    for step,group in sorted(by_step.items()):
        targets={float(row['shared_kl_target']) for row in group}
        assert len(targets)==1
        target=targets.pop()
        active=[float(row['actual_kl']) for row in group if row['stationary']=='False']
        span=(max(active)-min(active))/target if active else 0.
        maximum_span=max(maximum_span,span)
        assert span<1e-7
        inactive=[row for row in group if row['stationary']=='True']
        assert all(float(row['actual_kl'])==0 for row in inactive)
        schedule.append(dict(step=step,target=target,active_conditions=len(active),
            kl_saturated_conditions=sum(row['kl_saturated']=='True' for row in group),
            actual_active_min=min(active) if active else 0.,actual_active_max=max(active) if active else 0.,
            maximum_relative_span=span))
    write(HERE/'data/kl_schedule.csv',schedule)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].semilogy([r['step'] for r in schedule],[r['target'] if r['target'] else np.nan for r in schedule])
    axes[0].set_title('Shared realized KL target');axes[0].set_xlabel('Budget iteration');axes[0].grid(alpha=.2)
    axes[1].plot([r['step'] for r in schedule],[r['active_conditions'] for r in schedule],label='active')
    axes[1].plot([r['step'] for r in schedule],[r['kl_saturated_conditions'] for r in schedule],label='KL saturated')
    axes[1].set_title('Conditions participating in KL matching');axes[1].legend();axes[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(HERE/'figures/kl_matching.png',dpi=150);plt.close(fig)
    archive=ROOT/'runs/risky-natural-initial-numerical-failure'
    optimum=json.loads((HERE/'data/p3_optimum.json').read_text())
    opt_state=geometry(np.array([[optimum['theta_a'],-3*optimum['theta_a']]]))
    derivative_c=-float(opt_state['ge_phi'][0,0]-3*opt_state['ge_phi'][0,1])
    p3_multiplier=float(opt_state['var_v'][0]/derivative_c)
    prior_p3=[]
    for r in read(HERE.parent/'adaptive_constraint/data/summary.csv'):
        if r['policy_type']=='P3':
            feasible=float(r['final_failure_rate']) <= optimum['delta']
            prior_p3.append(dict(method=r['method'],objective=float(r['final_objective']),
                failure_rate=float(r['final_failure_rate']),feasible=feasible,
                feasible_objective_gap=optimum['objective']-float(r['final_objective']) if feasible else None))
    write(HERE/'data/p3_prior_constraint_reference.csv',prior_p3)
    provenance=dict(complete=True,historical_controls_verified=len(historical),method_equivalences_checked=len(equivalence),
        maximum_shared_realized_kl_span=maximum_span,
        initial_failed_run=str(archive.relative_to(ROOT)).replace('\\','/'),
        second_failed_run='runs/risky-natural-nonmodal-kl-failure',
        initial_run_is_not_in_primary_comparison=True,
        primary_budget_iterations=sum(int(r['updates']) for r in summary),
        primary_effective_updates=sum(int(r['effective_updates']) for r in summary),
        p3_constraint_multiplier_at_own_optimum=p3_multiplier,
        correction='Canonical policy coordinates authoritative; KL of actual representable updates; KL-saturated conditions logged separately; exact algebra for equivalent natural directions',
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'data/analysis.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    # Original measurements were checked above and are never rewritten here.
    manifest['sha256']={str(p.relative_to(HERE)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data','figures') for p in sorted((HERE/folder).rglob('*')) if p.is_file()}
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(provenance))


if __name__=='__main__':
    main()
