"""Paired seed-level action-sampling comparisons, without new policy training."""
import json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.purpose_controls.analyze import read,FIELDS
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,mean,interval
from .measure import ROOT,sha,checkpoint_source

HERE=Path(__file__).resolve().parent
METHODS=['H0','K0','K1','J0','J1','J2','J3']
MODES=['learned','deterministic','common']
BASE=ROOT/'studies/reward_design/locomotion2d/purpose_controls/results'


def analyze(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    episodes=[];provenance=[];costs=[]
    for r in read(BASE/'episodes.csv'):
        if int(r['amplitude_cm'])!=3:continue
        episodes.append(dict(method=r['method'],seed=int(r['seed']),mode='learned',episode=int(r['episode']),
            length=int(r['length']),reused=True,**{k:(r[k]=='True' if k in ['success','fall'] else float(r[k])) for k in FIELDS}))
    for seed in range(100,110):
        for method in METHODS:
            for mode in MODES[1:]:
                folder=raw/'audits'/f'{method}-seed{seed}-{mode}'
                result=json.loads((folder/'result.json').read_text())
                episodes.extend(dict(r,mode=mode,reused=False) for r in result['rows'])
                provenance.append(dict(result=str((folder/'result.json').relative_to(ROOT)),sha256=sha(folder/'result.json')))
                costs.append(dict(method=method,seed=seed,mode=mode,episodes=16,physical_steps=result['physical_steps'],seconds=result['seconds']))
    seeds=[];summary=[]
    for method in METHODS:
        for mode in MODES:
            for seed in range(100,110):
                rows=[r for r in episodes if (r['method'],r['mode'],r['seed'])==(method,mode,seed)];assert len(rows)==16
                seeds.append(dict(method=method,mode=mode,seed=seed,**{k:mean([r[k] for r in rows]) for k in FIELDS}))
            rows=[r for r in seeds if r['method']==method and r['mode']==mode]
            item=dict(method=method,mode=mode,seeds=10)
            for k in FIELDS:
                lo,hi=interval([r[k] for r in rows]);item.update({k:mean([r[k] for r in rows]),k+'_ci_low':lo,k+'_ci_high':hi})
            summary.append(item)
    lookup={(r['method'],r['mode'],r['seed']):r for r in seeds};differences=[]
    for mode in MODES:
        for a,b in [('K0','H0'),('K1','H0'),('K1','K0'),('J0','K0'),('J1','K0'),('J2','K1'),('J3','K1')]:
            for metric in FIELDS:
                values=[lookup[a,mode,s][metric]-lookup[b,mode,s][metric] for s in range(100,110)];lo,hi=interval(values)
                differences.append(dict(contrast=f'{a}-{b}',mode=mode,metric=metric,difference=mean(values),ci_low=lo,ci_high=hi))
    for method in METHODS:
        for mode in MODES[1:]:
            for metric in FIELDS:
                values=[lookup[method,mode,s][metric]-lookup[method,'learned',s][metric] for s in range(100,110)];lo,hi=interval(values)
                differences.append(dict(contrast=f'{mode}-learned',mode=method,metric=metric,difference=mean(values),ci_low=lo,ci_high=hi))
    for name,rows in [('episodes',episodes),('seed_metrics',seeds),('summary',summary),('paired_differences',differences),('experience',costs)]:table(out/f'{name}.csv',rows)
    parents={str((BASE/n).relative_to(ROOT)):sha(BASE/n) for n in ['manifest.json','episodes.csv','verification.json']}
    checkpoints=[dict(method=m,seed=s,path=str(checkpoint_source(m,s)[0].relative_to(ROOT)),sha256=sha(checkpoint_source(m,s)[0])) for s in range(100,110) for m in METHODS]
    (out/'provenance.json').write_text(json.dumps(dict(raw=str(raw.relative_to(ROOT)),parents=parents,checkpoints=checkpoints,audits=provenance),indent=2))
    execution=json.loads((raw/'execution.json').read_text())
    pilot_costs=[]
    for path in sorted((ROOT/'runs/locomotion2d-action-noise').glob('pilot*/**/result.json')):
        r=json.loads(path.read_text())
        pilot_costs.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
            method=r['method'],mode=r['mode'],episodes=r['episodes'],physical_steps=r['physical_steps'],seconds=r['seconds']))
    (out/'pilot_experience.json').write_text(json.dumps(dict(records=pilot_costs,
        physical_steps=sum(r['physical_steps'] for r in pilot_costs),training_steps=0,
        note='Includes the failed initial CPU-exp/GPU-exp equality trial and the corrected CUDA-exp trial; excluded from main comparisons.'),indent=2))
    text=['# A2：平均行動と探索分散による地形頑健性の切り分け','',
        '学習を追加せず、凹凸振幅3cmで7方式・既存10seedを比較しました。通常の確率的Actor（learned）はK研究から再利用し、決定論的Actor（deterministic）と共通のH0標準偏差（common）を新規評価しています。各条件16episode/seedです。','',
        '| 方式 | 通常の成功率 | 決定論的の成功率 | 共通ノイズの成功率 |','| --- | --- | --- | --- |']
    for method in METHODS:
        rows=[next(r for r in summary if r['method']==method and r['mode']==mode) for mode in MODES]
        text.append('| '+method+' | '+' | '.join(f"{r['success']:.2%}" for r in rows)+' |')
    text+=['','## 同じ学習地形の目的のみ対照に対する成功率差','',
        '| 比較 | Actor | 差 pt | 未補正95%対応t区間 pt |','| --- | --- | --- | --- |']
    for r in differences:
        if r['contrast'] in ['J0-K0','J1-K0','J2-K1','J3-K1'] and r['metric']=='success':
            text.append(f"| {r['contrast']} | {r['mode']} | {100*r['difference']:+.2f} | {100*r['ci_low']:+.2f}〜{100*r['ci_high']:+.2f} |")
    text+=['','## 解釈と限界','',
        '決定論的評価は平均行動を評価し、共通ノイズは8次元の標準偏差をseedごとのH0値に固定します。共通の標準正規乱数を使いますが、訪問状態・実トルク・接触は一致しません。ノイズは非線形な閉ループに作用するため、通常評価との差を独立した分散の寄与として加算分解することはできません。平均行動の頑健性と学習された分散の影響を区別する診断であり、物理機構の確定ではありません。','',
        '3cmは先行結果に基づく既選択条件です。既存10seedを再利用した探索的な機構診断であり、独立した新規seed確認ではありません。区間はseedを単位とする未補正95%対応t区間で、多重比較の補正はしていません。各条件16episodeでは稀な転倒率の保証はできません。','',
        '外乱（B2）、摩擦・波長（B3）、頑健性保護付き再学習（C）はこの結果に含まれません。機械仕事は消費電力ではありません。','',
        '## 実行・経験費用','',
        f"新規140条件・2,240episode、{execution['physical_steps']:,}制御step、追加学習0step。本バッチ{execution['seconds']/60:.1f}分、CUDA推論・CPU物理・4並列です。通常評価1,120episodeは再利用しています。試行の経験は別途pilot_experience.jsonに記録しています。",'',
        '[計画](../PROTOCOL.md) / [seed別](seed_metrics.csv) / [対応差](paired_differences.csv) / [費用](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(len(METHODS));width=.25
    for i,mode in enumerate(MODES):ax.bar(x+(i-1)*width,[100*next(r['success'] for r in summary if r['method']==m and r['mode']==mode) for m in METHODS],width,label=mode)
    ax.set(xticks=x,xticklabels=METHODS,ylabel='Success (%) at 3cm',ylim=(0,105));ax.legend();fig.tight_layout();fig.savefig(out/'success.png',dpi=160);plt.close(fig)
