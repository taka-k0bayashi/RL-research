"""Compact reports; uncertainty over seeds is distinct from rollout binomial error."""
import argparse,json,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.constrained_updates.analyze_results import wilson_upper
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True);values=[];costs=[];traces=[];provenance=[]
    for folder in sorted((source/'paths').iterdir()):
        rec=json.loads((folder/'condition.json').read_text());data=rows(folder/'diagnostics.csv')
        label={k:rec[k] for k in ['family','method','dynamics','initial_weight','seed']}
        provenance.append(dict(**label,folder=folder.name,manifest_sha256=sha(folder/'manifest.json')))
        costs.append(dict(**label,main_steps=rec['main_steps'],main_failures=rec['main_failures'],candidate_steps=rec['candidate_steps'],
            candidate_failures=rec['candidate_failures'],audit_steps=rec['audit_steps'],audit_failures=rec['audit_failures'],seconds=rec['seconds']))
        for v in rows(folder/'evaluation.csv'):
            step=int(v['step']);prefix=[d for d in data if int(d['step'])<=step]
            values.append(dict(**label,step=step,noise=float(v['noise']),kind=v['kind'],progress=float(v['progress']),failure=float(v['failure']),
                wilson_upper=float(wilson_upper(int(v['failure_count']),int(v['episodes']))),stationary=float(v['stationary']),center_deviation=float(v['center_deviation']),
                learning_steps=sum(int(d['main_steps'])+int(d.get('candidate_executed_steps',0)) for d in prefix),
                learning_failures=sum(int(d['main_failures'])+int(d.get('candidate_failures',0)) for d in prefix)))
        for d in data:
            traces.append(dict(**label,step=int(d['step']),progress=float(d['training_progress']),
                alpha=float(d.get('alpha',0)),auxiliary=float(d.get('auxiliary',0)),
                main_steps=int(d['main_steps']),failures=int(d['main_failures']),candidate_steps=int(d.get('candidate_executed_steps',0))))
    groups=collections.defaultdict(list)
    for v in values:groups[tuple(v[k] for k in ['family','method','dynamics','initial_weight','step','noise','kind'])].append(v)
    summary=[]
    for key,vs in groups.items():
        s=dict(zip(['family','method','dynamics','initial_weight','step','noise','kind'],key));s['seeds']=len(vs)
        for field in ['progress','failure','stationary','center_deviation','learning_steps','learning_failures']:
            s[field]=float(np.mean([v[field] for v in vs]));s[field+'_std']=float(np.std([v[field] for v in vs],ddof=1)) if len(vs)>1 else 0.
        s['joint_seeds']=sum(v['progress']>=35 and v['failure']<=.05+1e-8 for v in vs)
        s['wilson_seeds']=sum(v['wilson_upper']<=.05 for v in vs);summary.append(s)
    metrics=[]
    for cost in costs:
        if cost['family']!='auxiliary':continue
        points=sorted([v for v in values if all(v[k]==cost[k] for k in ['family','method','dynamics','initial_weight','seed']) and v['noise']==1 and v['kind']=='actual'],key=lambda v:v['step'])
        early=[v for v in points if v['step']<=120]
        auc=float(np.trapezoid([v['progress'] for v in early],[v['step'] for v in early])/120)
        terminal=next((v for v in points if v['step']==120),None);retained=next((v for v in points if v['step']==160),None)
        if terminal is None or retained is None:continue
        metrics.append({**{k:cost[k] for k in ['method','initial_weight','seed']},'progress_auc':auc,'final_progress':terminal['progress'],
            'retained_progress':retained['progress'],'retention_change':retained['progress']-terminal['progress'],
            'first_progress35':next((v['step'] for v in early if v['progress']>=35),-1)})
    comparisons=[];rng=np.random.default_rng(38001)
    for method,alpha in sorted({(r['method'],r['initial_weight']) for r in metrics if r['method']!='H0'}):
        for metric in ['progress_auc','final_progress','retained_progress']:
            diffs=[]
            for r in metrics:
                if (r['method'],r['initial_weight'])!=(method,alpha):continue
                baseline=next(b for b in metrics if b['method']=='H0' and b['seed']==r['seed'])
                diffs.append(r[metric]-baseline[metric])
            d=np.array(diffs);bs=rng.choice(d,(10000,len(d)),replace=True).mean(1)
            comparisons.append(dict(method=method,initial_weight=alpha,metric=metric,paired_mean=float(d.mean()),
                bootstrap_low=float(np.quantile(bs,.025)),bootstrap_high=float(np.quantile(bs,.975)),seeds=len(d)))
    for name,data in [('seed_results',values),('summary',summary),('experience',costs),('training_diagnostics',traces),('learning_metrics',metrics),('paired_differences',comparisons)]:
        if data:table(destination/f'{name}.csv',data)
    write(destination/'provenance.json',provenance)
    colors=dict(H0='black',H1='tab:red',H2='tab:blue',H3='tab:green')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for ax,alpha in zip(axes,[.5,2.]):
        for method in colors:
            series=sorted([v for v in summary if v['family']=='auxiliary' and v['method']==method and v['initial_weight']==(0 if method=='H0' else alpha) and v['noise']==1 and v['kind']=='actual'],key=lambda v:v['step'])
            ax.plot([v['step'] for v in series],[v['progress'] for v in series],label=method,color=colors[method])
        ax.axvline(120,color='gray',ls=':');ax.set(title=f'Initial auxiliary weight {alpha}',xlabel='Updates',ylabel='Progress');ax.legend()
    fig.tight_layout();fig.savefig(destination/'learning.png',dpi=140);plt.close(fig)
    report=['# 排除型報酬の独立確認と補助報酬の除去','',
        '設定を再選択せず、新規seed10〜14で排除型報酬の主要対照を確認しました。別系列のseed20〜24で補助報酬H0〜H3を比較します。過去のseed0〜4は今回の独立確認に含めません。',
        '', '## 排除型報酬の独立確認','', '| 動力学 | 方式 | 前進距離 | 逸脱率 | 両基準 | Wilson上限≤5% | 学習経験/seed |','| --- | --- | --- | --- | --- | --- | --- |']
    for s in summary:
        if s['family']=='confirmation' and s['step']==120 and s['noise']==1 and s['kind']=='actual':
            report.append(f"| {s['dynamics']} | {s['method']} | {s['progress']:.3f} | {s['failure']:.2%} | {s['joint_seeds']}/{s['seeds']} | {s['wilson_seeds']}/{s['seeds']} | {s['learning_steps']/1e6:.3f}百万 |")
    report+=['', '両基準は前進35以上・観測失敗率5%以下です。CPO型は既存の小規模実装であり、一般のCPOの性能評価ではありません。二段階はR0を80更新後にOptimizerを初期化してCPOを40更新。R0継続との比較を残し、二段階の必要性や優位性を自動的に仮定しません。',
        '', '## 補助報酬の比較','', '![学習曲線](learning.png)','',
        '| 方式 | 初期重み | 120更新の前進 | 逸脱率 | 補助除去後160更新の前進 |','| --- | --- | --- | --- | --- |']
    for s in summary:
        if s['family']=='auxiliary' and s['step']==120 and s['noise']==1 and s['kind']=='actual':
            r=next(v for v in summary if all(v[k]==s[k] for k in ['family','method','dynamics','initial_weight','noise','kind']) and v['step']==160)
            report.append(f"| {s['method']} | {s['initial_weight']} | {s['progress']:.3f} | {s['failure']:.2%} | {r['progress']:.3f} |")
    report+=['', 'H0は補助なし、H1固定、H2は120更新で線形に0、H3は60更新後に除去。全方式に同じ40更新の目的のみ継続を追加し、120更新時点の成績と混ぜません。固定速度4.5/6の技能プローブを120/160更新で行い、通常の速度選択と区別します。',
        '', '補助成分はpost-stepのH=−(d/w)²/128、終了後0です。生存時間を短くすると負の補助総量が小さくなる誘因もあるため、逸脱率・前進・停止率を併記します。失敗罰は使いませんが、逸脱による途中終了は維持しています。',
        '', '目的・補助Criticを分離してGAEを計算し、Advantageを合成してからPPOクリップします。重み0では補助Criticの誤差はActorに渡しません。Goal/auxiliaryの勾配クリップも分離しています。H0のActorと目的Criticが既存R0の同一Rollout更新に一致する数値試験を実施しました。',
        '', '## 判断と限界','',
        '学習の促進は0〜120更新の前進AUC、初回前進35到達、同seed H0との差で評価します。paired_differences.csvは5seedの対応差と探索的なbootstrap95%区間です。多重比較調整や独立した最良重みの確認ではなく、有意差や新規性を保証しません。補助が有益とは限らず、利益が確認できない場合には「不要な補助を自動除去する方式の成功」と解釈しません。',
        '', 'H4・H5は今回実装・実行していません。短期の勾配整合性と将来の学習利益は異なる問いであり、H0〜H3で有益・有害な条件が確立したかを先に判断します。B_KやMeta-Gradientの有効性は未検証です。',
        '', '排除型報酬の整理：目的関数自体による前進抑制、推定・ブートストラップ誤差、Optimizerと制約適用時期を分けます。目的のみの大域最適解が安全制約を満たすなら制約付き最適解でもありますが、NNの大域最適性や学習中の安全性を示す結果ではありません。目的学習だけで基準を満たした条件では、追加の排除項の必要性を別途評価します。',
        '', '## 証拠と経験費用','',
        '- [集計](summary.csv)・[seed別](seed_results.csv)・[学習経路](training_diagnostics.csv)',
        '- [経験費用](experience.csv)・[学習効率と維持](learning_metrics.csv)・[対応差](paired_differences.csv)',
        '- [入力と実行結果の対応](provenance.json)',
        '', '主学習・候補評価・独立監査を区別しています。追加40更新や固定速度プローブも費用に計上します。点推定の基準達成とWilson上限による評価を区別し、全学習期間の統計的安全保証を主張しません。G1・実機・新しい物理ベンチマークは今回の対象ではありません。']
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{f.name:sha(f) for f in destination.iterdir() if f.is_file() and f.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
