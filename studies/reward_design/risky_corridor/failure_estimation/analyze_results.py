"""Publish compact evidence for failure-estimator and normalization comparisons."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def read(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def table(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(rows,k):return float(np.mean([float(r[k]) for r in rows]))
def sd(rows,k):return float(np.std([float(r[k]) for r in rows]))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--paired',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    run=json.loads((a.train/'run.json').read_text());cfg=run['config']
    records=json.loads((a.train/'conditions.json').read_text());evaluations=[];diagnostics=[]
    for rec in records:
        folder=ROOT/rec['source_directory'];tag=f"{rec['source_method']}-seed{rec['seed']}"
        for name,target in [('evaluation',evaluations),('diagnostics',diagnostics)]:
            target.extend(dict(**{k:v for k,v in row.items() if k not in ['method','scale']},
                method=rec['method'],scale=rec['scale'],reused=int(rec['reused'])) for row in read(folder/f'{name}-{tag}.csv'))
    final=[r for r in evaluations if int(r['step'])==cfg['updates']]
    summaries=[]
    for scale in cfg['scales']:
        for method in cfg['methods']:
            for noise in [0.,1.]:
                group=[r for r in final if r['scale']==scale and r['method']==method and float(r['noise'])==noise]
                assert len(group)==len(cfg['seeds'])
                summaries.append(dict(method=method,scale=scale,noise=noise,seeds=len(group),progress_mean=avg(group,'progress'),
                    progress_std=sd(group,'progress'),failure_mean=avg(group,'failure'),stationary_mean=avg(group,'stationary'),
                    progress_pass_seeds=sum(float(r['progress'])>=35 for r in group),reused=int(group[0]['reused'])))
    table(a.output/'final_summary.csv',summaries);table(a.output/'evaluation.csv',evaluations)
    columns=['method','scale','seed','step','reused','progress','failures','zero_failure_rollout',
        'failure_advantage_mean_abs','normalization_scale','goal_grad_norm','weighted_failure_grad_norm',
        'gradient_cosine','gradient_cosine_defined','goal_dot_delta','weighted_failure_dot_delta','mc_goal_dot_delta',
        'actor_delta_norm','actor_grad_norm','critic_grad_norm','acceleration_mean','acceleration_log_std','turn_log_std',
        'goal_value_rmse','failure_value_rmse','goal_critic_trained','failure_critic_trained','policy_kl','update_clip_fraction']
    for scale in cfg['scales']:
        table(a.output/f'training_diagnostics_{scale}.csv',[{k:r[k] for k in columns} for r in diagnostics if r['scale']==scale])
    periods=[(1,1),(2,5),(6,10),(11,20),(21,40),(41,80),(81,120)]
    summary=[]
    for scale in cfg['scales']:
        for method in cfg['methods']:
            for low,high in periods:
                group=[r for r in diagnostics if r['scale']==scale and r['method']==method and low<=int(r['step'])<=high]
                zeros=[r for r in group if int(r['zero_failure_rollout'])]
                g=avg(group,'goal_grad_norm');f=avg(group,'weighted_failure_grad_norm')
                summary.append(dict(method=method,scale=scale,first_update=low,last_update=high,updates=len(group),
                    goal_norm_mean=g,weighted_failure_norm_mean=f,norm_ratio=f/g if g>1e-12 else '',
                    normalization_mean=avg(group,'normalization_scale'),acceleration_mean=avg(group,'acceleration_mean'),
                    zero_failure_updates=len(zeros),zero_failure_advantage_abs_mean=avg(zeros,'failure_advantage_mean_abs') if zeros else '',
                    negative_mc_goal_dot_updates=sum(float(r['mc_goal_dot_delta']) < -1e-10 for r in group)))
    table(a.output/'period_summary.csv',summary)
    paired=read(a.paired/'paired_gradients.csv');independent=read(a.paired/'independent_evaluation.csv')
    shutil.copy2(a.paired/'paired_gradients.csv',a.output/'paired_gradients.csv')
    shutil.copy2(a.paired/'independent_evaluation.csv',a.output/'independent_evaluation.csv')
    evaluation_summary=[]
    for source in sorted({r['source'] for r in independent}):
        for scale in cfg['scales']:
            for method in cfg['methods']:
                for noise in [0.,1.]:
                    group=[r for r in independent if r['source']==source and r['scale']==scale and r['method']==method and float(r['noise'])==noise]
                    assert len(group)==len(cfg['seeds'])
                    evaluation_summary.append(dict(source=source,scale=scale,method=method,noise=noise,
                        seeds=len(group),before_progress=avg(group,'before_progress'),after_progress=avg(group,'after_progress'),
                        delta_progress_mean=avg(group,'delta_progress'),delta_progress_std=sd(group,'delta_progress'),
                        before_failure=avg(group,'before_failure'),after_failure=avg(group,'after_failure'),
                        delta_failure_mean=avg(group,'delta_failure')))
    table(a.output/'independent_evaluation_summary.csv',evaluation_summary)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,scale in enumerate(cfg['scales']):
        for method in cfg['methods']:
            group=[r for r in evaluations if r['method']==method and r['scale']==scale and float(r['noise'])==0.]
            steps=sorted({int(r['step']) for r in group})
            for ax,key in zip(axes[row],['progress','stationary','failure']):
                values=[[float(r[key]) for r in group if int(r['step'])==s] for s in steps]
                m=np.mean(values,axis=1);s=np.std(values,axis=1)
                ax.plot(steps,m,label=method);ax.fill_between(steps,m-s,m+s,alpha=.1)
                ax.set_title(scale+': '+key);ax.set_xlabel('updates');ax.grid(alpha=.2)
        axes[row,0].axhline(35,color='gray',ls=':');axes[row,-1].legend()
    fig.tight_layout();fig.savefig(a.output/'learning_curves.png',dpi=150);plt.close(fig)
    tables=[]
    for scale in cfg['scales']:
        lines='\n'.join(f"| {r['method']} | {r['progress_mean']:.3f} ± {r['progress_std']:.3f} | {100*r['stationary_mean']:.2f}% | {100*r['failure_mean']:.2f}% | {r['progress_pass_seeds']}/{r['seeds']} |" for r in summaries if r['scale']==scale and r['noise']==0.)
        tables.append(f"### {scale}\n\n| 手法 | 前進距離 | 停止時間割合 | 逸脱率 | 前進基準35以上 |\n| --- | --- | --- | --- | --- |\n{lines}\n")
    outcome=[]
    for scale in cfg['scales']:
        counts={r['method']:r['progress_pass_seeds'] for r in summaries if r['scale']==scale and r['noise']==0.}
        outcome.append(scale+'：'+ '、'.join(f'{k}={v}/5seed' for k,v in counts.items())+'が前進基準を満たしました。')
        if counts['C3']==5 and counts['C4']==5:outcome.append(scale+'では、LOOなしのC3も走行を獲得しており、LOOは最終的な走行獲得の必要条件ではありません。')
        if counts['C0']==0 and counts['C1']==5:outcome.append(scale+'では、失敗Criticを残してλを1に変えたC1がC0と異なる結果になりました。ただしAdvantageだけでなく失敗Criticの学習targetもMCに変化します。')
        if counts['C0']==0 and counts['C5']==5:outcome.append(scale+'では、失敗0件バッチのActor信号だけを0にするC5で走行を獲得しました。これは診断的介入で、安全性保証ではありません。')
    paired_lines='\n'.join(f"| {r['source']} | {r['scale']} | {r['method']} | {r['delta_progress_mean']:+.4f} | {100*r['delta_failure_mean']:+.3f}pt |" for r in evaluation_summary if r['noise']==1.)
    training_seconds=sum(r['seconds'] for r in records if not r['reused'])
    report=f'''# 失敗Critic・GAE・軌跡baselineと正規化の切り分け

C0〜C5と2種類の正規化、計60条件（各120更新、5seed）を比較しました。50条件は新規CUDA学習、動的正規化のC0/C4計10条件は処理の完全一致を確認してB1/B3から再利用しました。条件付き補正・射影・補助報酬は使用しません。

## 結果

{chr(10).join(outcome)}

決定論的評価は各seed200エピソード。数値は平均±seed間標準偏差です。停止時間割合と停止方策のseed割合は異なります。

{chr(10).join(tables)}

![学習曲線：seed平均と標準偏差](learning_curves.png)

確率的評価を含む全値は[最終集計](final_summary.csv)、seed別・途中評価は[evaluation.csv](evaluation.csv)にあります。上の成功判定は前進基準であり、一般の安全性や未知条件への汎化の保証ではありません。

## 制御した差分

| 手法 | 失敗Critic | 失敗λ | Actor失敗Advantage |
| --- | --- | --- | --- |
| C0 | あり | .95 | 通常GAE |
| C1 | あり | 1 | 残り失敗return − 状態価値 |
| C2 | なし | .95 | 失敗までの時間で減衰 |
| C3 | なし | 1 | エピソード失敗F |
| C4 | なし | 1 | F − 他エピソードの平均F |
| C5 | あり | .95 | C0、ただし全バッチ失敗0件ならActor信号0 |

目的Criticと目的GAE λ=.95、失敗重み20、合成クリッピング、独立Actor/Critic Adamと勾配clip .5を共通にしました。C1の失敗CriticはMC target、C0/C5はGAE targetで学習します。C5はActorの失敗信号だけを0にし、Criticは通常どおり学習します。

dynamicは合成Advantageの標準偏差（下限.01、平均引きなし）。fixedは全方式・全seed・全更新で1.0です。固定値は結果を見て選ばず、報酬単位のまま比較するため事前に設定しました。固定値の網羅的な感度分析ではありません。Entropyとの相対スケール、clip、Adamの経路への影響も含む対照です。

C0とC4の再利用は、CPU/CUDAで同じデータ・RNG・更新後全パラメータがそれぞれB1/B3と完全一致するテスト、設定・実行runtime・元データmanifestの照合を条件にしました。元データの識別子とhashをprovenanceに残し、新規学習として数えません。

## 同じRolloutでの診断と独立した評価

初期方策と、B1/B3の各seedで最初に失敗0件を観測したバッチを使用しました。過去ログと失敗件数・前進量を照合しながら学習を再実行し、そのバッチを収集した直前のActorとCriticを復元しました。これは「初めて0件を観測したバッチ」であり、その後も失敗が発生しないことを意味しません。15の元方策・データを12方式で処理し、180通りの勾配・Adam更新診断を実施しています。

元方策ごとに同じ参照価値と同じRolloutを使用します。制御された1回の更新には全方式で新しいAdamを使い、過去のOptimizerモーメントを継続しません。1回とは4epochのPPO更新です。更新前後の勾配、clip fraction、実際のΔθと勾配内積を保存・検証しました。

学習用とは独立した環境・ノイズseedで、各1,000エピソードの決定論的／確率的評価を更新前後に行いました。前後には共通乱数を使います。以下は確率的評価の変化量を5seed平均したものです。目的の改善と失敗率の変化は同時に評価してください。

| 元方策・データ | 正規化 | 手法 | 前進距離の変化 | 逸脱率の変化 |
| --- | --- | --- | --- | --- |
{paired_lines}

[独立評価の全値](independent_evaluation.csv)と[集計](independent_evaluation_summary.csv)、[勾配診断](paired_gradients.csv)を公開しています。失敗0件は有限件数での観測であり、真の失敗率0や安全保証ではありません。

## 解釈の範囲

失敗0件バッチでも、C0/C1の価値予測由来のAdvantageが非ゼロであること自体は理論上の誤りではありません。C5は観測されなかった危険性を無視し得る、一般に不偏ではない診断的介入です。C3/C4の理想的な軌跡方策勾配のbaseline不変性も、実際のPPO・正規化・可変長ステップ平均での同値を保証しません。

MC目的参照との内積は同じRolloutの実行ステップ平均に基づく局所診断で、エピソード単位の不偏な期待勾配とは主張しません。実際の更新はEntropy・複数minibatch・Adamも含みます。更新後の勾配はPPO surrogateであり、真の目的変化は独立評価でも確認しました。cosineはgradient_cosine_defined列で未定義を区別します。失敗Critic未使用の条件では、そのRMSEを学習精度として解釈しません。

期間別の勾配ノルム比、正規化係数、加速度、失敗0件時の信号は[期間集計](period_summary.csv)に保存しました。[dynamicの全更新診断](training_diagnostics_dynamic.csv)と[fixedの全更新診断](training_diagnostics_fixed.csv)は小さい列集合だけを収録しています。大きい勾配・Δθ・checkpointはローカルruns/に保存します。

## 実行・再現

新規学習の条件別時間合計は{training_seconds/60:.1f}分。実デバイスは{run['device']}（{run['device_name']}）、PyTorch {run['torch_version']}、128並列です。60条件の全7,200更新、全checkpoint、入力／出力hash、有限値、保存したAdam差分と内積の再計算を検証しました。新規実行は50×120=6,000更新で、再利用分1,200更新と区別します。更新予算は共通ですが、早期終了により実行ステップ数は異なります。

設定と実行手順は[README](../README.md)、識別子・入力hash・実行記録は[provenance.json](provenance.json)、検証は[verification.json](verification.json)を参照してください。これらの結果は固定された小規模環境の比較であり、原因を単一要因に断定したり、他環境への一般化を保証したりしません。
'''
    (a.output/'RESULTS.md').write_text(report,encoding='utf-8')
    provenance=dict(train_run=run,conditions=records,paired_run=json.loads((a.paired/'run.json').read_text()),
        panels=json.loads((a.paired/'panels.json').read_text()),source_files={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ['.py','.toml']},
        analysis=dict(conditions=len(records),new_conditions=sum(not r['reused'] for r in records),reused_conditions=sum(r['reused'] for r in records),
            updates_per_condition=cfg['updates'],training_rows=len(diagnostics),paired_rows=len(paired),independent_evaluation_rows=len(independent),synthetic=False))
    (a.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    verification=dict(training=json.loads((a.train.parent/'training_verification.json').read_text()),
                      paired=json.loads((a.train.parent/'paired_verification.json').read_text()))
    (a.output/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    (a.output/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in a.output.iterdir() if p.is_file()},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=True,**provenance['analysis'])))


if __name__=='__main__':main()
