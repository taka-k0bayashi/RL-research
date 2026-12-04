"""Small scientific artifacts; reference/sample gradients remain in runs/."""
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

ROOT=Path(__file__).resolve().parents[4]


def read(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def table(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(rows,key):return float(np.mean([float(r[key]) for r in rows]))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    training=a.input/'train';gradient=a.input/'gradients/gradients'
    run=json.loads((training/'run.json').read_text());cfg=run['config'];records=json.loads((training/'conditions.json').read_text())
    evaluations=[];diagnostic_summary=[]
    for rec in records:
        for row in read(training/rec['evaluation_file']):evaluations.append(dict(row,reused=int(rec['reused'])))
        folder=ROOT/rec['source_directory'];prefix=f"{rec['source_method']}-seed{rec['seed']}"
        ds=read(folder/f'diagnostics-{prefix}.csv');zeros=[r for r in ds if int(r['zero_failure_rollout'])]
        diagnostic_summary.append(dict(arm=rec['arm'],method=rec['method'],seed=rec['seed'],reused=int(rec['reused']),
            failure_signal_identified=int(rec['method']!='PPO'),
            updates=len(ds),failures=sum(int(r['failures']) for r in ds),zero_failure_updates=len(zeros),
            zero_failure_advantage_abs=avg(zeros,'failure_advantage_mean_abs') if zeros else '',
            negative_mc_goal_dot=sum(float(r['mc_goal_dot_delta']) < -1e-10 for r in ds)))
    table(a.output/'evaluation.csv',evaluations);table(a.output/'training_diagnostic_summary.csv',diagnostic_summary)
    summaries=[]
    for arm,method in sorted({(r['arm'],r['method']) for r in records}):
        for noise in [0.,1.]:
            group=[r for r in evaluations if r['arm']==arm and r['method']==method and int(r['step'])==cfg['updates'] and float(r['noise'])==noise]
            assert len(group)==len(cfg['seeds'])
            summaries.append(dict(arm=arm,method=method,noise=noise,seeds=len(group),progress=avg(group,'progress'),
                progress_std=float(np.std([float(r['progress']) for r in group])),failure=avg(group,'failure'),stationary=avg(group,'stationary'),
                progress_pass_seeds=sum(float(r['progress'])>=35 for r in group)))
    table(a.output/'final_summary.csv',summaries)
    for name,source in [('gradient_summary.csv',gradient/'summary.csv'),('feasibility.csv',a.input/'feasibility/feasibility.csv')]:shutil.copy2(source,a.output/name)
    gs=read(gradient/'summary.csv');panels=json.loads((gradient/'panels.json').read_text())
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for row,arm in enumerate(['E0','E1']):
        for method in ['R0','PPO','C0','C1','C4','C5']:
            group=[r for r in evaluations if r['arm']==arm and r['method']==method and float(r['noise'])==0.]
            steps=sorted({int(r['step']) for r in group})
            for ax,key in zip(axes[row],['progress','failure','stationary']):
                ax.plot(steps,[avg([r for r in group if int(r['step'])==s],key) for s in steps],label=method)
                ax.set_title(arm+': '+key);ax.set_xlabel('updates');ax.grid(alpha=.2)
        axes[row,-1].legend()
    fig.tight_layout();fig.savefig(a.output/'learning_curves.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    names=[r['panel'] for r in panels]
    for method in ['C0','C1','C2','C3','C4','C5']:
        group=[next(r for r in gs if r['panel']==name and r['method']==method) for name in names]
        for ax,key in zip(axes,['estimated_bias_norm','variance']):
            ax.plot(range(len(names)),[float(r[key]) for r in group],marker='.',label=method)
            ax.set_yscale('symlog',linthresh=1e-6);ax.set_title(key);ax.set_xticks(range(len(names)),names,rotation=35,ha='right');ax.grid(alpha=.2)
    axes[-1].legend();fig.tight_layout();fig.savefig(a.output/'gradient_errors.png',dpi=150);plt.close(fig)
    methods_table='\n'.join(f"| {r['arm']} | {r['method']} | {r['progress']:.3f} ± {r['progress_std']:.3f} | {100*r['failure']:.2f}% | {100*r['stationary']:.2f}% | {r['progress_pass_seeds']}/5 |" for r in summaries if r['noise']==0.)
    grad_table='\n'.join(f"| {r['panel']} | {r['method']} | {float(r['estimated_bias_norm']):.5g} | {float(r['combined_mean_difference_se_norm']):.5g} | {float(r['variance']):.5g} | {r['cosine'] if int(r['cosine_defined']) else '未定義'} |" for r in gs)
    zero_refs=sorted({r['panel'] for r in gs if int(r['reference_failures'])==0})
    grad_run=json.loads((a.input/'gradients/run.json').read_text());gcfg=grad_run['config']
    lines=[]
    for arm in ['E0','E1']:
        line=arm+'の前進基準達成seed数：'+ '、'.join(f"{r['method']}={r['progress_pass_seeds']}/5" for r in summaries if r['arm']==arm and r['noise']==0.)+'。'
        lines.append(line)
    report=f'''# 失敗Criticのブートストラップ誤差と学習経路の検証

固定方策の失敗勾配、Actor側λとCritic targetの2×2比較、旋回外乱E1の6方式比較を実施しました。仮説は「不正確なCriticのブートストラップが、目的達成を阻害する自己強化過程に関与するか」です。誤差分解の数式が成立することと、停止の主要因を因果的に特定することは区別します。

## 学習結果

{chr(10).join(lines)}

| 環境・対照 | 方式 | 決定論的前進距離 | 逸脱率 | 停止時間割合 | 前進35以上 |
| --- | --- | --- | --- | --- | --- |
{methods_table}

![E0/E1の学習曲線](learning_curves.png)

確率的評価とseed別結果は[最終集計](final_summary.csv)・[評価CSV](evaluation.csv)。各評価は独立した1,000エピソードです。失敗0件は安全性保証ではありません。

## ActorのλとCritic targetを分離

目的GAEは全方式.95です。C0は失敗Actorλ=.95／targetλ=.95、C1は1／1です。actor095_target100は.95／1、actor100_target095は1／.95とし、各5seed・120更新を追加しました。対角はE0のC0/C1を再利用します。

この2×2比較はCriticの学習targetを固定したActorλの対照を含みます。ただし長期学習ではActorが変わると訪問状態とCriticの学習データも変わるため、これだけで完全な媒介効果の分離とは主張しません。固定方策の勾配診断では同じ凍結Critic・同じバッチを使います。

## クリッピングを外した失敗勾配

代表seed{gcfg['gradient_policy_seed']}の7方策（初期、2更新後、最初の失敗0件バッチの更新直前／直後、C0/C1/C4の学習後）を固定しました。2更新後が必ず同程度の減速を示すとは仮定せず、時点として識別します。最初の失敗0件時点は元ログの失敗件数・前進量と照合しながら再実行しています。C4学習後の失敗Criticは未学習であり、価値推定器の学習精度を比較する条件としては扱いません。

参照値は独立な{gcfg['reference_replicates']}反復×各{gcfg['reference_episodes']:,}エピソードです。baselineはさらに独立した{gcfg['baseline_episodes']:,}エピソードで推定しました。推定器は{gcfg['estimator_batch']}エピソード×独立{gcfg['estimator_batches']}バッチで比較します。参照用・baseline用・推定用の乱数を分離しています。

参照用の大きい環境群でも128件バッチのコース配分を繰り返し、参照・推定器のコース比率を一致させています。最初に開始した未調整比率での部分実行は中断・保管し、今回の結果には混ぜていません。

全方式で時間方向のscoreを加算し、エピソード数で平均します。実行ステップ数で割りません。PPO clipping・正規化・Adam・Entropyは使用しません。C0〜C5の重みだけを同じscoreに適用し、C0/C1は同じ凍結された失敗Criticを使います。正の失敗コスト勾配∇E[F]を比較し、Actorで最小化する際の負符号や重み20はここでは掛けません。

以下のBiasは推定平均と有限標本の参照平均との差のノルムです。真のBiasが既知という意味ではありません。参照反復からの平均誤差ノルムと推定平均の誤差ノルムを別々に保存し、差の合成SEも示します。このSEノルムはベクトルの標準誤差尺度で、95%信頼区間や多重比較を補正した検定ではありません。

| 方策 | 方式 | 推定Biasノルム | 差の合成SEノルム | 推定分散 | 参照とのcos |
| --- | --- | --- | --- | --- | --- |
{grad_table}

![勾配誤差と分散](gradient_errors.png)

参照で失敗が0件だった方策：{', '.join(zero_refs) if zero_refs else 'なし'}。該当条件では稀な失敗方向を識別できない可能性があり、参照が0だから真の勾配も0とは結論しません。cos未定義はcosine_defined列で区別します。分散はバッチ勾配の不偏標本分散のtraceです。代表seedの機構診断であり、5seed全体の勾配Biasを検証したものではありません。

## 旋回外乱の実現可能性

E1では、指令を範囲内に制限した後の旋回速度にσ={cfg['disturbance_sigma']}rad/sの独立Gaussian外乱を加えます。独立した環境RNGを使い、観測や報酬は変えません。σ=0ではE0と同じ物理遷移になることをテストしました。E2の遅延とE3の曲率変更は今回追加していません。

外乱値は報酬方式の学習結果を見る前に固定し、最大加速・速度4.5の設計フィードバック制御を各5seed×5,000エピソードで確認しました。全seedで前進35以上・逸脱率5%以下を満たす制御器があることをE1学習の実行条件にしています。[実現可能性の結果](feasibility.csv)を参照してください。Gaussian外乱は技能を獲得しても失敗が起こり得る構成ですが、有限評価から不可避な失敗率の下限を保証するものではありません。

E0/E1の比較はR0・通常合成報酬PPO・C0・C1・C4・C5です。Actor/CriticのOptimizerと勾配clipは共通にしました。通常PPOは合成Critic/GAEを用い、以前の共通勾配clipによる履歴PPOとは区別します。E0のC0/C1/C4/C5は更新の完全一致テストと入力hashを条件に20条件を再利用し、評価だけは今回と共通の1,000エピソードで再実行しました。

通常PPOには独立した失敗Criticがありません。学習診断集計のfailure_signal_identified=0では、参照成分の失敗Advantageを実際の合成Criticから分離した失敗信号とは解釈しません。合成Criticの残差も含めて更新されるため、参照値0だけで実際の失敗学習信号が消えたとは判定できません。

## 実行と解釈の限界

独立した学習条件は70（新規50・再利用20）、Actor／targetの2×2集計ではE0の対角10条件を再び参照します。重複を新規実験として数えません。各120更新、実デバイス{run['device']}（{run['device_name']}）、PyTorch {run['torch_version']}、128並列です。保存した全勾配ベクトル・Adam差分・checkpoint・入力hashを検証しました。大きいrawデータはruns/に保存します。

C5は危険性を無視し得る診断的介入です。C1/C4でも有限標本・PPO・訪問分布の変化があるため一般の不偏性や安全性は保証しません。推定誤差の方向、固定targetの対照、外乱下の性能が整合しても、報酬設計の問題が全て解消されたとは結論しません。ブートストラップ誤差・経験分布の変化・最適化を分け、今回測定できた範囲で判断してください。

再現手順は[README](../README.md)、入力・実行記録は[provenance.json](provenance.json)、検証結果は[verification.json](verification.json)に保存しています。
'''
    (a.output/'RESULTS.md').write_text(report,encoding='utf-8')
    provenance=dict(training_run=run,conditions=records,gradient_run=grad_run,gradient_panels=panels,
        feasibility_run=json.loads((a.input/'feasibility/run.json').read_text()),
        analysis=dict(conditions=len(records),new_conditions=sum(not r['reused'] for r in records),reused_conditions=sum(r['reused'] for r in records),
            gradient_panels=len(panels),gradient_rows=len(gs),evaluation_rows=len(evaluations),synthetic=False))
    (a.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    verification={name:json.loads((a.input/(name+'_verification.json')).read_text()) for name in ['train','gradients','feasibility']}
    (a.output/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    (a.output/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in a.output.iterdir() if p.is_file()},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=True,**provenance['analysis'])))


if __name__=='__main__':main()
