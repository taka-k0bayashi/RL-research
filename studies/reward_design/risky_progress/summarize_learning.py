"""Rebuild research aggregates and check executed inputs across learning studies."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def aggregate(rows, grouping):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in grouping), []).append(row)
    result = []
    for key, members in sorted(groups.items()):
        entry = dict(zip(grouping, key))
        entry.update(runs=len(members), final_successes=sum(r['final_success'] == 'True' for r in members))
        for column in ('final_objective', 'final_skill', 'final_failure_rate', 'objective_min', 'failure_max'):
            values = np.array([float(r[column]) for r in members])
            entry[column+'_mean'] = float(values.mean())
            entry[column+'_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.
        maintained = [int(r['maintained_success_from']) for r in members if r['maintained_success_from']]
        entry['maintained_step_median_among_successes'] = float(np.median(maintained)) if maintained else None
        result.append(entry)
    return result


def refresh_manifest(study):
    path = study / 'manifest.json'
    manifest = json.loads(path.read_text())
    # Preserve and recheck every existing measurement before adding derived artifacts.
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((study/name).read_bytes()).hexdigest() == expected, (study,name)
    manifest['sha256'] = {str(p.relative_to(study)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data','figures') for p in sorted((study/folder).rglob('*')) if p.is_file()}
    path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


def main():
    sampled = HERE/'sampled_learning'
    rows = read_csv(sampled/'data/summary.csv')
    exact = {(r['policy_type'],r['method']):float(r['final_objective'])
             for r in read_csv(HERE/'exact_learning/data/summary.csv')}
    aggregates = aggregate(rows, ['policy_type','method','batch_size'])
    for row in aggregates:
        row['exact_final_objective'] = exact[(row['policy_type'],row['method'])]
        row['sampled_minus_exact_objective'] = row['final_objective_mean']-row['exact_final_objective']
    write_csv(sampled/'data/aggregate.csv',aggregates)
    paired=[]
    for policy in range(4):
        for batch in (32,128,512):
            chosen={(r['method'],int(r['seed'])):r for r in rows
                if r['policy_type']==f'P{policy}' and int(r['batch_size'])==batch}
            delta=np.array([float(chosen[('E',seed)]['final_objective'])-float(chosen[('D',seed)]['final_objective'])
                            for seed in range(20)])
            paired.append(dict(policy_type=f'P{policy}',batch_size=batch,seeds=20,
                mean_E_minus_D=float(delta.mean()),paired_difference_std=float(delta.std(ddof=1))))
    write_csv(sampled/'data/de_comparison.csv',paired)
    curves=read_csv(sampled/'data/learning.csv.gz')
    for metric in ('skill','failure_rate'):
        fig,axes=plt.subplots(4,3,figsize=(14,12),sharex=True)
        for policy in range(4):
            for j,batch in enumerate((32,128,512)):
                for method in 'ABCDE':
                    chosen=[r for r in curves if r['policy_type']==f'P{policy}' and r['method']==method and int(r['batch_size'])==batch]
                    values=np.array([[float(r[metric]) for r in chosen if int(r['seed'])==seed] for seed in range(20)])
                    steps=[int(r['step']) for r in chosen if r['seed']=='0']
                    line,=axes[policy,j].plot(steps,np.median(values,axis=0),label=method)
                    axes[policy,j].fill_between(steps,*np.quantile(values,[.1,.9],axis=0),alpha=.1,color=line.get_color())
                axes[policy,j].set_title(f'P{policy} N={batch} / {metric}');axes[policy,j].grid(alpha=.2)
        axes[0,0].legend(ncol=5);fig.tight_layout();fig.savefig(sampled/f'figures/{metric}.png',dpi=140);plt.close(fig)
    old=ROOT/'runs/risky-sampled-checkpoint-label-first-run'
    if old.exists():
        assert (old/'data/summary.csv').read_bytes()==(sampled/'data/summary.csv').read_bytes()
        assert gzip.decompress((old/'data/learning.csv.gz').read_bytes())==gzip.decompress((sampled/'data/learning.csv.gz').read_bytes())
        (sampled/'data/reexecution.json').write_text(json.dumps(dict(
            first_execution_archive=str(old.relative_to(ROOT)).replace('\\','/'),
            reason='Correct intermediate checkpoint labels and verify against recorded states',
            identical_summary=True,identical_decompressed_learning=True),indent=2)+'\n',encoding='utf-8')
    write_csv(HERE/'shared_network/data/aggregate.csv',aggregate(read_csv(HERE/'shared_network/data/summary.csv'),['mode','method']))
    evidence=[]
    for name in ('exact_learning','sampled_learning','shared_network','adaptive_constraint','adaptive_auxiliary','multistep'):
        study=HERE/name
        run=json.loads((study/'data/run.json').read_text())
        for path, expected in run['input_sha256'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,(name,path)
        refresh_manifest(study)
        evidence.append(dict(study=name,device=run['device'],elapsed_seconds=run['elapsed_seconds']))
    print(json.dumps(evidence))


if __name__=='__main__':
    main()
