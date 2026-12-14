"""Recomputable tables, cost-inclusive removal comparisons and finite-horizon weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.pbrs_horizon.run_experiment import ROOT, specifications, key, legacy, table, write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows, sha


def build_tables(source):
    evaluations=[]; costs=[]; metrics=[]; traces=[]; decisions=[]; provenance=[]
    for spec in specifications(True):
        folder=legacy(spec) if spec['reused'] else source/'paths'/key(spec)
        rec=json.loads((folder/'condition.json').read_text()); ds=rows(folder/'diagnostics.csv'); ev=rows(folder/'evaluation.csv')
        select=rows(folder/'decisions.csv') if (folder/'decisions.csv').exists() else []
        switch=None if spec['reused'] else rec['switch_step']
        meta=dict(tag=spec['tag'],seed=spec['seed'],family=spec['family'])
        for r in ev:
            evaluations.append(dict(**meta,step=int(r['step']),noise=float(r['noise']),success=float(r['success']),failure=float(r['failure'])))
        for r in select:
            decisions.append(dict(**meta,completed_updates=int(r['completed_updates']),success=float(r['success']),gradient_ratio=float(r['gradient_ratio']),
                                  remove=r['remove']=='True',episodes=int(r['episodes']),steps=int(r['executed_steps']),failures=int(r['failure_count'])))
        main=sum(int(r['main_steps']) for r in ds); selection=sum(int(r['executed_steps']) for r in select)
        costs.append(dict(**meta,reused=spec['reused'],executed_updates=0 if spec['reused'] else rec['executed_updates'],
                          main_steps=main,decision_steps=selection,learning_total_steps=main+selection,
                          main_failures=sum(int(r['main_failures']) for r in ds),decision_failures=sum(int(r['failure_count']) for r in select),
                          audit_steps=rec['audit_steps'],audit_failures=rec['audit_failures'],all_measured_steps=main+selection+rec['audit_steps'],
                          seconds=0. if spec['reused'] else rec['seconds']))
        curve=sorted([r for r in ev if float(r['noise'])==1.],key=lambda r:int(r['step']))
        success=[float(r['success']) for r in curve]; steps=[int(r['step']) for r in curve]
        first=next((t for t,v in zip(steps,success) if v>=.8),None)
        sustained=next((steps[i] for i in range(len(steps)) if min(success[i:])>=.8),None)
        first_training=next((int(d['step']) for d in ds if int(d['main_successes'])>0),None)
        metric=dict(**meta,auxiliary_lambda=spec['auxiliary_lambda'],zero_value=spec['zero_value'],switch_step=-1 if switch is None else switch,
                    first_training_success=-1 if first_training is None else first_training,
                    auc120=float(np.trapezoid(success[:7],steps[:7])/120),auc160=float(np.trapezoid(success,steps)/160),
                    success120=success[steps.index(120)],success160=success[-1],failure160=float(curve[-1]['failure']))
        for name,step in [('first80',first),('sustained80',sustained)]:
            metric[name+'_step']=-1 if step is None else step
            metric[name+'_experience']=-1 if step is None else sum(int(r['main_steps']) for r in ds if int(r['step'])<=step)+sum(int(r['executed_steps']) for r in select if int(r['completed_updates'])<step)
        metrics.append(metric)
        for d in ds:
            t=int(d['step'])
            if t%5==0 or first_training is not None and abs(t-first_training)<=1:
                fields=['value_rmse','aux_adv_std','goal_grad_norm','aux_grad_norm','goal_dot_delta','aux_dot_delta','alpha','main_successes']
                traces.append(dict(**meta,step=t,**{k:float(f'{float(d[k]):.7g}') for k in fields}))
        provenance.append(dict(**meta,reused=spec['reused'],source=str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),manifest_sha256=sha(folder/'manifest.json')))
    summary=[]
    for tag in sorted({r['tag'] for r in metrics}):
        group=[r for r in metrics if r['tag']==tag]; c=[r for r in costs if r['tag']==tag]
        summary.append(dict(tag=tag,seeds=len(group),success120=float(np.mean([r['success120'] for r in group])),
                            success160=float(np.mean([r['success160'] for r in group])),success160_std=float(np.std([r['success160'] for r in group],ddof=1)),
                            auc120=float(np.mean([r['auc120'] for r in group])),auc160=float(np.mean([r['auc160'] for r in group])),
                            success80_seeds=sum(r['success160']>=.8 for r in group),sustained80_seeds=sum(r['sustained80_step']>=0 for r in group),
                            mean_learning_steps=float(np.mean([r['learning_total_steps'] for r in c])),mean_decision_steps=float(np.mean([r['decision_steps'] for r in c])),
                            mean_all_measured_steps=float(np.mean([r['all_measured_steps'] for r in c])),
                            mean_learning_failures=float(np.mean([r['main_failures']+r['decision_failures'] for r in c]))))
    paired=[]
    for tag in ['D0','D2','D3','D4','D5']:
        for field in ['success160','auc160','learning_total_steps','all_measured_steps','learning_failures']:
            difference=[]
            for seed in range(40,45):
                if field in ['success160','auc160']:
                    values={r['tag']:r[field] for r in metrics if r['seed']==seed}
                else:
                    values={r['tag']:(r['main_failures']+r['decision_failures'] if field=='learning_failures' else r[field]) for r in costs if r['seed']==seed}
                difference.append(values[tag]-values['D1'])
            mean=float(np.mean(difference)); error=float(2.776445105*np.std(difference,ddof=1)/np.sqrt(5))
            paired.append(dict(tag=tag,reference='D1',metric=field,paired_mean_difference=mean,unadjusted_t95_low=mean-error,unadjusted_t95_high=mean+error))
    weights=[]
    for lam in [0.,.5,.9,.95,.99,1.]:
        for remaining in [1,5,20,60,128]:
            # Future error stops at T-t-1; current-state baseline coefficient is always -1.
            n=remaining-1
            weights.append(dict(auxiliary_lambda=lam,remaining_steps=remaining,future_error_coefficient=1-lam**n,
                                current_error_coefficient=-1.,infinite_mean_reference=-1. if lam==1. else 1/(1-lam)))
    return dict(evaluation=evaluations,experience=costs,learning_metrics=metrics,summary=summary,signal_traces=traces,
                decisions=decisions,paired_differences=paired,finite_horizon_weights=weights),provenance


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True); tables,provenance=build_tables(source)
    for name,data in tables.items():
        # Even if no rule fired, adaptive methods still produced decisions.
        assert data,name
        table(destination/f'{name}.csv',data)
    write(destination/'provenance.json',provenance)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,mode in zip(axes[:2],['learned','zero']):
        for i,lam in enumerate([0.,.5,.9,.95,.99,1.]):
            curve=[np.mean([r['success'] for r in tables['evaluation'] if r['tag']==f'K{i}-{mode}' and r['noise']==1 and r['step']==t]) for t in range(0,161,20)]
            ax.plot(range(0,161,20),curve,label=str(lam))
        ax.set(title=f'Auxiliary value: {mode}',xlabel='Updates',ylabel='Goal success',ylim=(-.02,1.02)); ax.legend()
    for i in range(6):
        curve=[np.mean([r['success'] for r in tables['evaluation'] if r['tag']==f'D{i}' and r['noise']==1 and r['step']==t]) for t in range(0,161,20)]
        axes[2].plot(range(0,161,20),curve,label=f'D{i}')
    axes[2].set(title='Held-out removal rules',xlabel='Updates',ylabel='Goal success',ylim=(-.02,1.02)); axes[2].legend()
    fig.tight_layout(); fig.savefig(destination/'learning_curves.png',dpi=140); plt.close(fig)
    report=['# 補助GAEの時間範囲とPBRSの自動除去','',
            '補助Actorのλだけを変更する比較と、設定選択に使わなかったseed40〜44での除去判定を分けました。新規80経路・12,800更新、既存λ=.95の160更新維持対照10経路を再利用しています。',
            '', '![学習曲線](learning_curves.png)','', '| 方式 | 到達率120 | 到達率160 | 160時点80%達成 | AUC160 | 学習総経験/seed | 判定経験/seed |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:
        report.append(f"| {r['tag']} | {r['success120']:.2%} | {r['success160']:.2%} | {r['success80_seeds']}/5 | {r['auc160']:.4f} | {r['mean_learning_steps']:,.0f} | {r['mean_decision_steps']:,.0f} |")
    report += ['', '## 補助GAEの時間範囲','',
               'K0〜K5はλ=0/.5/.9/.95/.99/1です。learnedは補助価値を学習し、zeroは出力0を固定します。目的GAEと補助Criticの学習targetはすべて.95のまま、補助重み2を160更新まで維持しました。Actorは9次元、Criticは残り時間を含む10次元です。λ=.95のK3-learned/zeroのみ、同一更新の数値一致を確認した旧L3/L0を再利用しています。その他のλは新規学習です。',
               '', '誤差の将来項の重みは(1−λ)λ^(k−1)、有限の残りnステップでは将来項の総係数は1−λ^(n−1)です。[係数表](finite_horizon_weights.csv)は解析値で、性能予測ではありません。λ=1で未来誤差項は消えますが、現在状態のbaseline、有限標本、正規化、PPOによる更新差は残り得ます。',
               '', '## 新規seedでの除去判定','',
               'D0は維持、D1は40更新後に除去、D2/D3は独立評価の到達率20%/80%以上、D4は勾配比r=2||gH||/(||gG||+1e−8)≤.5、D5は到達率20%以上かつr≤.5で除去します。D4/D5は事前に閾値を固定した探索的比較です。10更新ごとに次の更新の前に判定し、除去後は再導入しません。最大150更新まで判定します。',
               '', 'D2〜D5は各判定で512本の確率的エピソードを使用し、D4にも同じ判定評価費用を割り当てています。判定は学習・監査と異なる乱数系列を使用し、Critic学習には渡しません。独立監査は全方式共通で20更新ごとに5,000本×決定論的/確率的Actorです。同じ監査条件を各時点で再利用しており、判定データとは別です。',
               '', '## 固定40更新との比較と費用','',
               '上表の学習総経験は主学習と判定用評価の合計で、最終評価などの共通監査は別です。経験表のall_measured_stepsと対応差には監査を含む全計測経験も掲載します。判定に必要な追加費用を無視して自動除去が効率的とは判定しません。実失敗数も主学習・判定・監査で分離しています。',
               '', '| 自動/維持方式−固定40 | 到達率160の対応差 | 学習総経験の対応差 |', '| --- | --- | --- |']
    for tag in ['D0','D2','D3','D4','D5']:
        a=next(r for r in tables['paired_differences'] if r['tag']==tag and r['metric']=='success160')
        b=next(r for r in tables['paired_differences'] if r['tag']==tag and r['metric']=='learning_total_steps')
        report.append(f"| {tag}−D1 | {a['paired_mean_difference']:+.2%} | {b['paired_mean_difference']:+,.0f} |")
    report += ['', '[対応差](paired_differences.csv)のt区間は5seedの未補正の記述的区間で、多重比較を補正していません。[seed別指標](learning_metrics.csv)には初回成功、80%初到達・以降の観測点で維持する時点と、その時点までの主学習＋判定経験を保存します。未達は−1で、成功したseedだけの平均による優位性は主張しません。観測間隔は20更新なので正確な到達時刻ではありません。',
               '', '## 再現性と限界','',
               '新規経路はCUDA上で学習し、20更新ごとに全Optimizer、CPU/CUDA乱数、環境Generator、除去状態を保存しました。実Adam差分、目的/補助の時間和・エピソード平均勾配、毎更新の信号をrunsに保存し、公開CSVには5更新間隔と初回成功近傍を掲載します。生勾配は正規化・PPO・Adam後の実更新と同じではありません。',
               '', '1環境と5seedによる比較です。自動除去の成功や補助信号の自然消滅を保証しません。学習率・ネットワーク追加探索、残差関数の新方式、報酬3成分の統合、他環境への適用は今回の実験範囲に含めません。',
               '', '- [集計](summary.csv)・[seed別曲線](evaluation.csv)・[学習指標](learning_metrics.csv)',
               '- [除去判断](decisions.csv)・[経験費用](experience.csv)・[対応差](paired_differences.csv)',
               '- [信号経路](signal_traces.csv)・[時間係数](finite_horizon_weights.csv)・[出力対応](provenance.json)']
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{p.name:sha(p) for p in destination.iterdir() if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); analyze(a.input,a.output)
