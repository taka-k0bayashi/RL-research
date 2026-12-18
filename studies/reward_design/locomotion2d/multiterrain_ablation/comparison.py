import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from .analyze import write_csv,read,verify_evaluation


def compare_m4(raw,out):
    out=Path(out);old=ROOT/'studies/reward_design/locomotion2d/protected_directions/results/seed_metrics.csv'
    rows=list(csv.DictReader((out/'seed_metrics.csv').open(encoding='utf-8')))
    baseline=[r for r in csv.DictReader(old.open(encoding='utf-8')) if r['method']=='M4']
    assert len(baseline)==140
    source_checks=[]
    for seed in range(100,110):
        folder=ROOT/'runs/locomotion2d-protected-directions/main/paths'/f'M4-seed{seed}'
        for audit in read(folder/'audit_map.json')['audits']:
            path=ROOT/audit['result'];assert sha(path)==audit['sha256']
            result=verify_evaluation(path)
            source_checks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
            for row in baseline:
                if int(row['seed'])==seed and int(row['coordinate'])==audit['update'] and row['case']==audit['case']:
                    assert abs(float(row['success'])-result['success'])<1e-12
    for r in rows+baseline:r['reused_prior_M4']=r['method']=='M4'
    write_csv(out/'comparison_seed_metrics.csv',rows+baseline)
    differences=[];summary=[]
    for endpoint in ['budget','final']:
        for case in ['flat','rough1','rough2','rough3','rough5','forward09','backward09']:
            for method in ['N0','N1','N2','N3','M4']:
                selected=[r for r in rows+baseline if r['method']==method and r['endpoint']==endpoint and r['case']==case]
                assert len(selected)==10
                summary.append(dict(method=method,endpoint=endpoint,case=case,reused_prior_M4=method=='M4',
                    **{m:float(np.mean([float(r[m]) for r in selected])) for m in ['success','fall','goal','matched_work_rate']}))
            for method in ['N0','N1','N2','N3']:
                for metric in ['success','fall','goal','matched_work_rate']:
                    a={int(r['seed']):float(r[metric]) for r in rows if r['method']==method and r['endpoint']==endpoint and r['case']==case}
                    b={int(r['seed']):float(r[metric]) for r in baseline if r['endpoint']==endpoint and r['case']==case}
                    d=np.array([a[s]-b[s] for s in sorted(a)]);half=2.2621571628540993*d.std(ddof=1)/np.sqrt(10)
                    differences.append(dict(method=method,baseline='M4_reused',endpoint=endpoint,case=case,metric=metric,
                        mean=float(d.mean()),low=float(d.mean()-half),high=float(d.mean()+half),n=10))
    write_csv(out/'comparison_summary.csv',summary);write_csv(out/'comparison_paired.csv',differences)
    text=['','## 既存M4との比較','',
        'M4は新規学習せず、同一監査パネルの既存結果を検証して再利用した。未補正対応t区間はcomparison_paired.csv。',
        '|方式|時点|3cm成功率|5cm成功率|平地同速度域仕事率W|','|---|---|---:|---:|---:|']
    for method in ['N0','N1','N2','N3','M4']:
        for endpoint in ['budget','final']:
            subset={r['case']:r for r in summary if r['method']==method and r['endpoint']==endpoint}
            text.append(f"|{method}|{endpoint}|{subset['rough3']['success']:.1%}|{subset['rough5']['success']:.1%}|{subset['flat']['matched_work_rate']:.1f}|")
    with (out/'RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n'.join(text)+'\n')
    (out/'comparison_verification.json').write_text(json.dumps(dict(passed=True,M4_reused=True,
        source_csv_sha256=sha(old),source_audits=source_checks,new_paths=40,paired_rows=len(differences)),indent=2))
