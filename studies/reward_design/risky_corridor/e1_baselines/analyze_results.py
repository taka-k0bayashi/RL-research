"""Publish E1 estimation, independent beta and gated tradeoff results."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.signal_ablation.verify_results import read
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write
from studies.reward_design.risky_corridor.bootstrap_audit.run_experiment import sha

ROOT=Path(__file__).resolve().parents[4]


def avg(rows,key):return float(np.mean([float(r[key]) for r in rows]))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    diagnostic=a.input/'diagnostics/diagnostics';gate=json.loads((diagnostic/'gate.json').read_text())
    cfg=json.loads((a.input/'baselines/run.json').read_text())['config']
    stages=['baselines']+(['conditional'] if gate['conditional_comparison_authorized'] else [])
    all_records=[];evaluations=[];beta_rows=[]
    for stage in stages:
        records=json.loads((a.input/stage/'conditions.json').read_text())
        for record in records:
            all_records.append(dict(stage=stage,**record))
            for row in read(a.input/stage/record['evaluation_file']):
                evaluations.append(dict(**{k:v for k,v in row.items() if k not in ['method','penalty','arm']},
                    stage=stage,method=record['method'],penalty=record['penalty'],reused=int(record['reused'])))
            if record['method']=='M4':
                folder=ROOT/record['source_directory'];prefix=f"{record['source_method']}-seed{record['seed']}"
                for row in read(folder/f'diagnostics-{prefix}.csv'):
                    beta_rows.append({key:row[key] for key in ['method','seed','step','beta','beta_denominator','calibration_batches','calibration_episodes',
                        'calibration_executed_steps','calibration_allocated_steps','calibration_failures','progress','failures']})
    table(a.output/'evaluation.csv',evaluations);table(a.output/'beta_learning.csv',beta_rows)
    summaries=[];experience=[]
    for stage,method,penalty in sorted({(r['stage'],r['method'],r['penalty']) for r in all_records}):
        records=[r for r in all_records if r['stage']==stage and r['method']==method and r['penalty']==penalty]
        experience.append(dict(stage=stage,method=method,penalty=penalty,seeds=len(records),reused_conditions=sum(r['reused'] for r in records),
            main_executed_steps=sum(r['executed_steps'] for r in records),main_allocated_steps=sum(r['allocated_steps'] for r in records),
            calibration_executed_steps=sum(r['calibration_executed_steps'] for r in records),calibration_allocated_steps=sum(r['calibration_allocated_steps'] for r in records),
            calibration_episodes=sum(r['calibration_episodes'] for r in records),calibration_failures=sum(r['calibration_failures'] for r in records),
            total_executed_steps=sum(r['executed_steps']+r['calibration_executed_steps'] for r in records)))
        for noise in [0.,1.]:
            group=[r for r in evaluations if r['stage']==stage and r['method']==method and float(r['penalty'])==penalty and int(r['step'])==cfg['updates'] and float(r['noise'])==noise]
            assert len(group)==len(cfg['seeds'])
            summaries.append(dict(stage=stage,method=method,penalty=penalty,noise=noise,seeds=len(group),progress=avg(group,'progress'),
                progress_std=float(np.std([float(r['progress']) for r in group])),failure=avg(group,'failure'),stationary=avg(group,'stationary'),
                combined_reward=avg(group,'progress')/50-penalty*avg(group,'failure'),progress_pass_seeds=sum(float(r['progress'])>=35 for r in group)))
    table(a.output/'final_summary.csv',summaries);table(a.output/'experience.csv',experience)
    for name in ['gradient_summary.csv','updates.csv','independent_evaluation.csv','gate.json','panels.json']:
        shutil.copy2(diagnostic/name,a.output/name)
    gradients=read(diagnostic/'gradient_summary.csv');updates=read(diagnostic/'updates.csv');ev=read(diagnostic/'independent_evaluation.csv')
    classifications=[]
    for row in gradients:
        panel,method=row['panel'],row['method'];update=next(r for r in updates if r['panel']==panel and r['method']==method)
        after=next(r for r in ev if r['panel']==panel and r['method']==method and float(r['noise'])==1.)
        admitted=next(g for g in gate['panels'] if g['panel']==panel)['suppression_confirmed']
        point=float(row['reference_cross_dot']);se=(float(row['reference_upper_bound'])-point)/2
        if admitted:label='reference_local_suppression'
        elif point-2*se<=0:label='reference_sign_uncertain'
        elif float(row['estimated_goal_dot_combined'])<0:label='estimated_direction_conflict'
        elif float(update['reference_goal_dot_adam'])<0:label='adam_delta_conflict'
        elif float(after['delta_progress'])<0:label='finite_update_or_evaluation_noise'
        else:label='no_suppression_detected'
        classifications.append(dict(panel=panel,method=method,diagnostic_category=label,
            reference_cross_dot=row['reference_cross_dot'],reference_upper_bound=row['reference_upper_bound'],
            estimated_goal_dot_combined=row['estimated_goal_dot_combined'],reference_goal_dot_adam=update['reference_goal_dot_adam'],
            stochastic_delta_progress=after['delta_progress'],stochastic_delta_failure=after['delta_failure']))
    table(a.output/'classification.csv',classifications)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for method in ['M0','M1','M2','M3','M4','M5']:
        rows=[r for r in evaluations if r['stage']=='baselines' and r['method']==method and float(r['noise'])==0.]
        steps=sorted({int(r['step']) for r in rows})
        for ax,key in zip(axes,['progress','failure','stationary']):
            ax.plot(steps,[avg([r for r in rows if int(r['step'])==step],key) for step in steps],label=method)
            ax.set_title(key);ax.set_xlabel('updates');ax.grid(alpha=.2)
    axes[-1].legend();fig.tight_layout();fig.savefig(a.output/'baseline_learning.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5))
    steps=sorted({int(r['step']) for r in beta_rows})
    values=[[float(r['beta']) for r in beta_rows if int(r['step'])==s] for s in steps]
    m=np.mean(values,axis=1);s=np.std(values,axis=1);ax.plot(steps,m);ax.fill_between(steps,np.maximum(0,m-s),np.minimum(1,m+s),alpha=.2)
    ax.set(xlabel='updates',ylabel='independently calibrated beta',ylim=(0,1));ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.output/'beta_learning.png',dpi=150);plt.close(fig)
    if 'conditional' in stages:
        fig,ax=plt.subplots(figsize=(6,4))
        for method in ['U','Q','P']:
            rows=[r for r in summaries if r['stage']=='conditional' and r['method']==method and r['noise']==1.]
            ax.plot([r['progress'] for r in rows],[r['failure'] for r in rows],marker='o',label=method)
            for r in rows:ax.annotate(str(r['penalty']), (r['progress'],r['failure']))
        ax.set(xlabel='progress (stochastic actor)',ylabel='failure rate');ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(a.output/'conditional_tradeoff.png',dpi=150);plt.close(fig)
    baseline_table='\n'.join(f"| {r['method']} | {r['progress']:.3f} ± {r['progress_std']:.3f} | {100*r['failure']:.2f}% | {r['combined_reward']:.4f} | {r['progress_pass_seeds']}/5 |" for r in summaries if r['stage']=='baselines' and r['noise']==1.)
    gate_table='\n'.join(f"| {g['panel']} | {g['reference_cross_dot']:.6g} | {g['reference_cross_dot_jackknife_se']:.6g} | {g['reference_upper_operational_bound']:.6g} | {g['suppression_confirmed']} |" for g in gate['panels'])
    grad_table='\n'.join(f"| {r['panel']} | {r['method']} | {float(r['estimated_bias_norm']):.5g} | {float(r['variance']):.5g} | {float(r['beta']):.3f} |" for r in gradients)
    new=sum(not r['reused'] for r in all_records);reused=sum(r['reused'] for r in all_records)
    extra=sum(r['calibration_executed_steps'] for r in all_records)
    optional='事前の実行条件を満たさなかったため、本比較は実施していません。条件付き補正や射影の効果を未実施のまま主張しません。'
    if 'conditional' in stages:
        opt_table='\n'.join(f"| {r['method']} | {r['penalty']:g} | {r['progress']:.3f} | {100*r['failure']:.2f}% | {r['combined_reward']:.4f} |" for r in summaries if r['stage']=='conditional' and r['noise']==1.)
        optional=f'''事前の実行条件を満たしたため、U=無条件LOO、Q=同一コース内の平均速度K近傍LOO、P=目的成分に対する排除成分の射影を、重み1/5/10/20×5seedで比較しました。重み20のUはM2の5条件を共有します。

| 手法 | 重み | 確率的前進距離 | 逸脱率 | 合成J |
| --- | --- | --- | --- | --- |
{opt_table}

![前進と失敗率のトレードオフ](conditional_tradeoff.png)

Qは平均前進速度が近い他の7エピソードを同一コース内から選び、自己を除外します。候補なしは信号0、近傍距離・件数をraw診断に記録しました。事後の平均速度による選択バイアスや、近傍距離が大きい場合の不確かさは残ります。Pは合成PPOクリッピングの共通branchから成分勾配を作り、minibatchごとに排除成分を射影します。実際のAdam差分・期待報酬・安全性の保護は保証しません。各重みでJの定義も変わるため、異なる重みのJを同じ目的の最適性として順位付けしません。'''
    report=f'''# E1の目的・失敗勾配とbaseline選択

外乱E1（σ=.8rad/s）で、報酬の局所的な最適化方向、勾配推定、Adamの実更新、有限幅の方策変化を分けて比較しました。参照値にも標本誤差があり、報酬による前進抑制を直ちに報酬設計の誤りとは呼びません。

## 参照合成勾配による局所的な前進抑制

代表seed0の初期、C1の20/120更新、C4の20/120更新、C5の120更新を固定しました。各方策で独立4反復×16,384エピソードの目的・失敗勾配を測り、さらに独立4,096件でbaselineを推定しました。推定器は独立256バッチ×128件、β校正は別の32バッチ×128件です。参照・推定器とも128件のコース配分を反復し、環境数による分布差を混ぜません。

参照では時間方向のscoreを加算してエピソード数で平均し、正規化・PPO・Adam・Entropyを使いません。目的・失敗の参照からgJ=gG−20gFを作ります。目的GAEの推定値とMC目的推定値も保存しています。

| 固定方策 | 交差反復のgG·gJ | jackknife SE | 点推定+2SE | 実行条件を満たす |
| --- | --- | --- | --- | --- |
{gate_table}

同じ参照標本同士の内積には積の推定誤差があるため、異なる反復間の内積を平均しました。全4反復の同一反復内積が負、かつ交差反復推定+2×leave-one-replicate jackknife SEが負の方策が一つでもあれば、条件付き補正・射影の比較へ進むと事前に定めました。これは4反復に基づく保守的な実行規則であり、95%信頼保証・多重比較を補正した検定・全状態での定理ではありません。

## Baselineの比較

M0=MC＋状態baseline、M1=MC、M2=MC＋LOO、M3=β=.5の混合、M4=独立校正したβ、M5=失敗0件時だけ失敗GAE信号を0にする方式です。M5はMC方式ではなく診断的な例外として扱います。全方式で目的GAE=.95、重み20、合成クリッピング、120更新・5seed、同じ正規化規則と独立Actor/Critic Adam・勾配clipを使います。

確率的Actorによる評価（環境外乱も有効）、各seed1,000エピソードの結果です。

| 手法 | 前進距離 | 逸脱率 | 合成J=距離/50−20F | 前進35以上 |
| --- | --- | --- | --- | --- |
{baseline_table}

![baselineの学習曲線](baseline_learning.png)

決定論的評価・全seed・途中評価は[最終集計](final_summary.csv)と[評価CSV](evaluation.csv)に保存しました。M0/M2/M5の15条件は前のE1と更新の完全一致をテストし再利用し、M1/M3/M4の15条件を新規学習しました。

## βと経験費用

M4は各更新前に、現在の方策とCriticを固定した独立8バッチ×128エピソードを収集してβを推定します。主RolloutのRNG状態は校正の前後で保存・復元し、校正データはActor/Criticの学習に混ぜません。βは勾配ベクトルの中心化した共分散／分散比で計算し、[0,1]に制限します。分母が0ならβ=0を採用します。有限8バッチの推定なので、真の最小分散βを既知として扱いません。

![M4のβ：seed平均±標準偏差](beta_learning.png)

主学習と独立校正の実行／割当ステップ、エピソード、標本失敗数は[experience.csv](experience.csv)と[βログ](beta_learning.csv)に区別しました。新規学習の校正用実行ステップ合計は{extra:,}です。M4は同じ120更新でも追加経験を使うため、他方式より経験効率が高いとは、この比較だけで主張しません。M0/M3/M4は失敗CriticをMC targetで学習し、M2は失敗Criticを使いません。Critic群の共通クリップにより、β=0のM4とM2の長期学習が完全に同じになるとは保証しません。

## 固定方策での推定誤差と実更新

| 固定方策 | 手法 | 失敗勾配の推定Biasノルム | 分散trace | β |
| --- | --- | --- | --- | --- |
{grad_table}

Biasは有限参照平均との差であり、真のBiasが既知という意味ではありません。参照のSE・cosの定義可否・失敗件数も[勾配集計](gradient_summary.csv)に記録しています。代表1seedの機構診断であり、全seedにおける偏りの検証とは区別します。

同じ元方策・Critic・データを使う各方式の1回のPPO更新（4epoch）について、実際のAdam差分と参照目的勾配との内積を記録しました。全方式で新しいAdamを使い、履歴のモーメントを再現する介入ではありません。別の環境・ノイズseedによる1,000エピソードの前後評価も実施しました。[実更新](updates.csv)、[独立評価](independent_evaluation.csv)、[段階別の診断分類](classification.csv)を参照してください。

分類は参照で局所抑制が確認された場合、参照の符号が不確かな場合、推定方向が対立する場合、Adam差分が対立する場合、確率的評価だけが悪化した場合を順に示す探索的なラベルです。排他的な因果説明や正式な統計検定ではありません。確率的評価が参照の対象であり、決定論的Actorの性能と同一の期待値とは扱いません。PPO surrogateの成分内積と、クリッピングなしの参照勾配の内積も混同しません。

## 条件付き補正・射影の比較

{optional}

## 実行・再現と限界

baseline比較は30条件（新規15・再利用15）です。条件付き比較を実行した場合は60条件（新規55・共有U対照5）を別に扱い、共有する5条件を独立実験として重複計上しません。今回掲載する表の条件延べ数は{len(all_records)}、新規実行は{new}、再利用・共有の表上の登場数は{reused}です。校正・固定方策の診断に使った経験も学習費用とは分けて記録しています。

実デバイス・時間・設定・入力hashは[provenance.json](provenance.json)、数値検証は[verification.json](verification.json)、手順は[README](../README.md)。保存したAdam差分と成分勾配の内積、β校正ベクトル、参照統計、checkpoint、入力／出力hashを検証しています。大きいベクトル・checkpointはruns/に保存しました。有限標本・PPO・動的正規化・可変長ステップ平均・Adamを含む学習について、不偏性・安全性・新規性・他環境での優位性は保証しません。
'''
    (a.output/'RESULTS.md').write_text(report,encoding='utf-8')
    verification={stage:json.loads((a.input/(stage+'_verification.json')).read_text()) for stage in ['diagnostics',*stages]}
    write(a.output/'verification.json',verification)
    provenance=dict(runs={stage:json.loads((a.input/stage/'run.json').read_text()) for stage in ['diagnostics',*stages]},conditions=all_records,
        analysis=dict(conditional_executed='conditional' in stages,baseline_conditions=30,conditional_conditions=60 if 'conditional' in stages else 0,
            gradient_panels=len(gate['panels']),gradient_rows=len(gradients),new_conditions=new,condition_appearances=len(all_records),synthetic=False))
    write(a.output/'provenance.json',provenance)
    write(a.output/'manifest.json',{p.name:sha(p) for p in a.output.iterdir() if p.is_file()})
    print(json.dumps(dict(complete=True,**provenance['analysis'])))


if __name__=='__main__':main()
