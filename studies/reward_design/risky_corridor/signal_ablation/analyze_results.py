"""Summarize verified signal ablations; raw snapshots/vectors stay outside reports."""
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

HERE = Path(__file__).resolve().parent
METHODS = ['B0', 'B1', 'B2', 'B3', 'B4']


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired', type=Path, required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    run = json.loads((a.train/'run.json').read_text())
    config = run['config']; final_step = config['updates']
    conditions = json.loads((a.train/'conditions.json').read_text())
    assert len(conditions) == len(config['seeds'])*len(METHODS)
    evaluations = []; diagnostics = []
    for record in conditions:
        suffix = f"{record['method']}-seed{record['seed']}.csv"
        evaluations += read(a.train/('evaluation-'+suffix))
        diagnostics += read(a.train/('diagnostics-'+suffix))
    paired = read(a.paired/'paired_gradients.csv')
    historical = read(a.paired/'historical_critic.csv')
    summaries = []
    for method in METHODS:
        for noise in [0., 1.]:
            group = [r for r in evaluations if r['method'] == method and int(r['step']) == final_step and float(r['noise']) == noise]
            assert len(group) == len(config['seeds'])
            summaries.append(dict(method=method, noise=noise, seeds=len(group),
                progress_mean=mean(group, 'progress'), progress_std=float(np.std([float(r['progress']) for r in group])),
                failure_mean=mean(group, 'failure'), stationary_mean=mean(group, 'stationary'),
                progress_pass_seeds=sum(float(r['progress']) >= 35 for r in group)))
    write(a.output/'final_summary.csv', summaries)
    write(a.output/'evaluation.csv', evaluations)
    # Small reviewable diagnostics. Full vectors and all inactive-value fields remain in runs/.
    columns = ['method','seed','step','progress','failures','zero_failure_rollout',
        'failure_advantage_mean_abs','normalization_scale','goal_grad_norm','weighted_failure_grad_norm',
        'gradient_cosine','gradient_cosine_defined','value_residual_grad_norm','goal_dot_delta',
        'weighted_failure_dot_delta','value_residual_dot_delta','mc_goal_dot_delta',
        'total_surrogate_dot_delta','actor_delta_norm','actor_grad_norm','critic_grad_norm',
        'policy_kl','update_clip_fraction','acceleration_mean','turn_mean',
        'acceleration_log_std','turn_log_std','goal_value_rmse','failure_value_rmse','combined_value_rmse',
        'goal_explained_variance','failure_explained_variance','combined_explained_variance',
        'goal_critic_trained','failure_critic_trained','combined_critic_trained',
        'goal_component_reference_only','failure_advantage_identified','baseline_residual_advantage_mean_abs']
    write(a.output/'training_diagnostics.csv', [{k:r[k] for k in columns} for r in diagnostics])
    shutil.copy2(a.paired/'paired_gradients.csv', a.output/'paired_gradients.csv')
    shutil.copy2(a.paired/'historical_critic.csv', a.output/'historical_critic.csv')
    zero_summary = []
    for method in METHODS:
        all_rows = [r for r in diagnostics if r['method'] == method]
        zero = [r for r in all_rows if int(r['zero_failure_rollout'])]
        defined = [r for r in all_rows if int(r['gradient_cosine_defined'])]
        zero_summary.append(dict(method=method, updates=len(all_rows), zero_failure_updates=len(zero),
            zero_failure_advantage_abs_mean=mean(zero, 'failure_advantage_mean_abs') if zero else '',
            zero_baseline_residual_abs_mean=mean(zero, 'baseline_residual_advantage_mean_abs') if zero else '',
            negative_goal_dot_updates=sum(float(r['goal_dot_delta']) < -1e-10 for r in all_rows),
            negative_mc_goal_dot_updates=sum(float(r['mc_goal_dot_delta']) < -1e-10 for r in all_rows),
            defined_cosine_updates=len(defined), gradient_cosine_mean=mean(defined, 'gradient_cosine') if defined else '',
            actor_grad_norm_mean=mean(all_rows, 'actor_grad_norm'), critic_grad_norm_mean=mean(all_rows, 'critic_grad_norm')))
    write(a.output/'gradient_summary.csv', zero_summary)
    contrasts = []
    for source, step, seed in sorted({(r['source'], int(r['checkpoint']), int(r['seed'])) for r in paired}):
        group = {r['method']:r for r in paired if r['source'] == source and int(r['checkpoint']) == step and int(r['seed']) == seed}
        for left, right in [('B0','B1'), ('B1','B2'), ('B3','B4')]:
            x, y = group[left], group[right]
            contrasts.append(dict(source=source, checkpoint=step, seed=seed, contrast=left+'_'+right,
                initial_total_norm_difference=float(y['total_surrogate_grad_norm'])-float(x['total_surrogate_grad_norm']),
                after_total_norm_difference=float(y['after_total_surrogate_grad_norm'])-float(x['after_total_surrogate_grad_norm']),
                actual_delta_norm_difference=float(y['actor_delta_norm'])-float(x['actor_delta_norm']),
                goal_dot_delta_difference=float(y['goal_dot_delta'])-float(x['goal_dot_delta']),
                mc_goal_dot_delta_difference=float(y['mc_goal_dot_delta'])-float(x['mc_goal_dot_delta'])))
    write(a.output/'paired_contrasts.csv', contrasts)
    old_rows = []
    for method in ['PPO_standard', 'R1']:
        for seed in config['seeds']:
            path = a.history/f'evaluation-{method}-seed{seed}.csv'
            group = read(path)
            old_rows += [dict(control=method, **r) for r in group if int(r['step']) == final_step]
    write(a.output/'historical_final.csv', old_rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for method in METHODS:
        group = [r for r in evaluations if r['method'] == method and float(r['noise']) == 0.]
        steps = sorted({int(r['step']) for r in group})
        for ax, key in zip(axes, ['progress','failure','stationary']):
            values = [[float(r[key]) for r in group if int(r['step']) == step] for step in steps]
            avg = np.mean(values, axis=1); sd = np.std(values, axis=1)
            ax.plot(steps, avg, label=method); ax.fill_between(steps, avg-sd, avg+sd, alpha=.12)
            ax.set_xlabel('PPO updates'); ax.set_title(key); ax.grid(alpha=.2)
    axes[0].axhline(35, ls=':', color='gray'); axes[-1].legend()
    fig.tight_layout(); fig.savefig(a.output/'learning_curves.png', dpi=150); plt.close(fig)
    table = '\n'.join(f"| {r['method']} | {r['progress_mean']:.3f} ± {r['progress_std']:.3f} | {100*r['stationary_mean']:.2f}% | {100*r['failure_mean']:.2f}% | {r['progress_pass_seeds']}/{r['seeds']} |" for r in summaries if r['noise'] == 0.)
    stochastic = '\n'.join(f"| {r['method']} | {r['progress_mean']:.3f} | {100*r['failure_mean']:.2f}% |" for r in summaries if r['noise'] == 1.)
    zero_table = '\n'.join(f"| {r['method']} | {r['zero_failure_updates']} | {r['zero_failure_advantage_abs_mean']} | {r['negative_mc_goal_dot_updates']} |" for r in zero_summary)
    total_seconds = sum(r['seconds'] for r in conditions)
    text = f'''# 報酬信号の推定・信用割当・PPOクリッピングの切り分け

25条件（B0〜B4×5seed）、各{final_step}更新を完了しました。同じRolloutを使う125通りの事前診断も別に実施しました。条件付き補正・勾配射影・補助報酬は使用していません。

## 最終評価

決定論的評価。各seed200エピソード、平均±seed間標準偏差。合格列は前進距離35以上を満たしたseed数です。

| 手法 | 前進距離 | 停止時間割合 | 逸脱率 | 前進基準 |
| --- | --- | --- | --- | --- |
{table}

確率的評価（学習時の探索分布を使用）。

| 手法 | 前進距離 | 逸脱率 |
| --- | --- | --- |
{stochastic}

![学習曲線：平均とseed間標準偏差](learning_curves.png)

## 比較で分離したもの

B0は合成Critic/GAE＋合成クリッピング、B1は成分別Critic/GAE＋合成クリッピング、B2はB1の個別クリッピング版です。B3は目的GAEと失敗の軌跡単位無条件LOOを合成してクリッピングし、B4は同じ信号を個別にクリッピングします。B1対B2、B3対B4がクリッピングだけの対照です。B1対B3は失敗の推定方法と信用割当を同時に変える比較です。

全方式で合成Advantageの標準偏差（下限0.01、平均引きなし）を共通の正規化規則に使います。個別クリッピングでも同じ係数で両成分を割ります。信号自体が違うため、規則の共通化は数値上の尺度の完全一致を意味しません。ActorとCriticは独立のAdam・独立の勾配クリップ0.5です。成分別Criticは重みなしの二つのMSEを学習し、そのCritic群をまとめてクリップします。

従来の通常PPO/R1は[履歴対照CSV](historical_final.csv)に保存しました。今回の正規化・Optimizer・勾配クリップ変更を含むため、履歴からの変化をCriticだけの効果とは結論しません。主比較で原因が確定しない場合は、正規化と勾配クリップの追加対照が必要です。

## 同じRolloutによる勾配診断

各seedの初期Actor、履歴R1/通常PPOの20・120更新Actorから各128エピソードを収集し、同じデータを5方式で処理しました。保存方策にはAdamモーメントがないため、全方式で新しいAdamを使う局所的な介入です。履歴の更新を再現する実験ではありません。

Criticを比較可能にするため、学習済みActorには同seed・同更新の履歴R1の目的Criticを共通参照として使い、失敗Criticは0、合成Criticは目的Criticと同じ予測に初期化しました。この参照は対象Actorに対する正確な価値ではありません。初期の確率比1だけでなく、4epoch更新後の勾配とclip fractionも[診断CSV](paired_gradients.csv)に記録しました。[対照間の差](paired_contrasts.csv)も公開しています。

実際のAdam差分Δθと全成分の勾配ベクトルを保存し、内積を独立に再計算しました。学習の全{len(diagnostics)}更新についても、更新差分の和と最終Actorの変化を照合しています。ベクトル・checkpointは大きいためローカルのruns/に保存し、Gitには集計だけを収録します。

B0の目的・失敗成分は未学習の参照Criticによる分解であり、実際の合成Criticから失敗価値を一意に分離した値ではありません。合成Advantageとの差は残差として明示します。goal_component_reference_only、failure_advantage_identified、各critic_trained列を確認してください。

## 失敗0件の更新と実際の更新方向

| 手法 | 失敗0件の更新数 | その更新の失敗Advantage絶対値平均 | MC目的参照との内積が負の更新数 |
| --- | --- | --- | --- |
{zero_table}

B3/B4のLOOは失敗0件なら厳密に0です。B1/B2の失敗GAEはCritic予測に依存します。B0では上記の参照・残差を合わせて解釈する必要があり、非ゼロの残差だけで「過去の失敗推定が残った」とは判定できません。

MC目的参照は、同じRolloutの残り目的returnを使う実行ステップ平均の方向です。エピソード単位の不偏勾配とは主張しません。内積は有限標本の局所診断で、実際の期待前進の改善を保証しません。更新後の参照はPPO surrogateの方向です。実際のΔθにはEntropy項と複数minibatchのAdam更新も含まれます。cosine未定義の行はgradient_cosine_defined=0で区別します。

各Criticの誤差・Explained Variance・勾配ノルム、加速度出力とlog stdは[学習診断](training_diagnostics.csv)にあります。未使用Criticの値は学習精度として集計しません。加速度出力はtanh後の正規化値、log stdはクランプ前のパラメータです。履歴Critic自身の予測誤差は[別CSV](historical_critic.csv)に保存しました。

## 実行・再現と限界

実デバイスは{run['device']}（{run['device_name']}）、PyTorch {run['torch_version']}、128並列環境。条件別処理時間の合計は{total_seconds/60:.1f}分でした。CUDA割当・実更新・全checkpoint・全更新差分・入力ハッシュ・出力manifestを検証しています。各方式120回の更新予算は同じですが、早期終了により実行経験数は異なります。

この比較は小規模な固定環境の5seedであり、安全性保証や新規性を示すものではありません。停止からの回復を観測しても、単一要素の原因と一般化しません。全方式が変わる正規化・クリップの影響と、主比較で分離できた差は区別します。

再現手順と設定は[研究手順](../README.md)、機械可読の集計は[最終評価](final_summary.csv)・[勾配集計](gradient_summary.csv)、証跡は[provenance.json](provenance.json)を参照してください。
'''
    (a.output/'RESULTS.md').write_text(text, encoding='utf-8')
    provenance = dict(train_run=run, conditions=conditions,
        paired_run=json.loads((a.paired/'run.json').read_text()),
        paired_checkpoint_inputs=json.loads((a.paired/'checkpoint_inputs.json').read_text()),
        source_files={p.name:digest(p) for p in HERE.iterdir() if p.is_file() and p.suffix in ['.py','.toml']},
        historical_inputs={p.name:digest(p) for p in a.history.glob('evaluation-*.csv')},
        analysis=dict(conditions=len(conditions), paired_rows=len(paired), training_rows=len(diagnostics),
                      final_step=final_step, synthetic=False))
    (a.output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    (a.output/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in a.output.iterdir() if p.is_file()}, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(complete=True, conditions=len(conditions), paired_rows=len(paired), training_rows=len(diagnostics))))


if __name__ == '__main__':
    main()
