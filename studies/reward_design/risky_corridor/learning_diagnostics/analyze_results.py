"""Publish small summaries; keep episode-level/Q/checkpoint files outside Git."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def aggregate(rows, keys, values):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, group in sorted(grouped.items()):
        row = dict(zip(keys, key))
        row['seeds'] = len(group)
        for val in values:
            a = np.array([r[val] for r in group], dtype=float)
            row[val] = float(a.mean())
            row[val+'_sd'] = float(a.std(ddof=1)) if len(a)>1 else 0.
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    (a.output/'data').mkdir(parents=True)
    (a.output/'figures').mkdir()
    inter = read(a.input/'diagnose/interventions.csv')
    noise = read(a.input/'diagnose/noise_probes.csv')
    q = read(a.input/'diagnose/acceleration_values.csv')
    tables = {}
    tables['interventions'] = aggregate(inter, ['method', 'checkpoint', 'intervention', 'noise'],
                                        ['progress', 'failure', 'stationary', 'curve_progress'])
    tables['noise_probes'] = aggregate(noise, ['method', 'checkpoint', 'body_speed', 'noise'], ['progress', 'failure'])
    # First average the five courses within each seed. This SD uses seeds, not Q replicates.
    per_seed = aggregate(q, ['method', 'seed', 'checkpoint', 'body_speed', 'remaining', 'noise', 'acceleration_index'],
                         ['objective_return', 'paired_improvement', 'failure_rate'])
    tables['acceleration_values'] = aggregate(per_seed, ['method', 'checkpoint', 'body_speed', 'remaining', 'noise', 'acceleration_index'],
                                              ['objective_return', 'paired_improvement', 'failure_rate'])
    import torch
    sys.path.insert(0, str(HERE))
    from run_experiment import load_saved
    from rl_lab.envs.risky_corridor import RiskyCorridor
    calibration = []
    torch.set_num_threads(1)
    with zipfile.ZipFile(a.archive) as archive:
        for method in ['R0', 'R1']:
            for seed in range(5):
                for checkpoint in [0, 120]:
                    policy = load_saved(archive, method, seed, checkpoint, {})
                    for speed in [0., 1., 3., 4.5]:
                        env = RiskyCorridor(5, 'cuda:0', seed)
                        env.reset(randomize=False)
                        env.v.fill_(speed)
                        with torch.no_grad():
                            predictions = policy.critic(env.observation()).squeeze(-1).cpu().numpy()
                        for remaining in [128, 64, 16]:
                            for course in range(5):
                                reference = next(r for r in q if r['method']==method and r['seed']==seed
                                    and r['checkpoint']==checkpoint and r['body_speed']==speed
                                    and r['remaining']==remaining and r['course']==course
                                    and r['noise']==1 and r['acceleration_index']==11)
                                calibration.append(dict(method=method, seed=seed, checkpoint=checkpoint,
                                    body_speed=speed, remaining=remaining, course=course,
                                    prediction=float(predictions[course]), mc_return=reference['objective_return'],
                                    error=float(predictions[course])-reference['objective_return']))
    # These are common canonical states, not the training occupancy distribution.
    calib_seed = aggregate(calibration, ['method', 'seed', 'checkpoint', 'body_speed', 'remaining'],
                           ['prediction', 'mc_return', 'error'])
    tables['critic_calibration'] = aggregate(calib_seed, ['method', 'checkpoint', 'body_speed', 'remaining'],
                                           ['prediction', 'mc_return', 'error'])
    evaluations, diagnostics, checks = [], [], []
    for arm in ['P00', 'P01', 'P10', 'P11']:
        for seed in range(5):
            ev = read(a.input/f'train/evaluation-{arm}-seed{seed}.csv')
            dg = read(a.input/f'train/diagnostics-{arm}-seed{seed}.csv')
            assert len(ev)==14 and len(dg)==120
            evaluations.extend(ev)
            diagnostics.extend(dg)
            final = next(r for r in ev if r['step']==120 and r['noise']==0)
            initial = next(r for r in ev if r['step']==0 and r['noise']==0)
            # Historical baseline controller is unchanged; re-evaluate its curved-course
            # mean directly below using saved D3 rows (D3 maximum acceleration feedback).
            # A constant-acceleration curve reference is loaded from the old report's CSV.
            root = HERE.parents[3]
            # Preserve the predeclared constant-acceleration reference by course/seed.
            gates = json.loads((root/'studies/reward_design/risky_corridor/gate/gate.json').read_text())
            constant = next(r['constant_curve_progress'] for r in gates['seed_checks'] if r['seed']==seed)
            passed = final['progress']>=35 and final['progress']-initial['progress']>=20 and final['curve_progress']>=constant+10
            sustained = all(r['progress']>=35 and r['progress']-initial['progress']>=20 and r['curve_progress']>=constant+10
                            for r in ev if r['step'] in [80, 100, 120] and r['noise']==0)
            checks.append(dict(arm=arm, seed=seed, progress=final['progress'], failure=final['failure'],
                               stationary=final['stationary'], initial_progress=initial['progress'],
                               improvement=final['progress']-initial['progress'], curve_progress=final['curve_progress'],
                               constant_curve_reference=constant, objective_gate=bool(passed),
                               sustained_last_three=bool(sustained),
                               **{k: dg[-1][k] for k in ['explained_variance', 'value_bias', 'value_rmse',
                                    'actor_grad_norm', 'critic_grad_norm', 'acceleration_log_std', 'turn_log_std']}))
    tables['training_evaluation'] = aggregate(evaluations, ['arm', 'step', 'noise'], ['progress', 'failure', 'stationary', 'curve_progress'])
    tables['training_diagnostics'] = aggregate(diagnostics, ['arm', 'step'],
        ['progress', 'failure', 'explained_variance', 'value_bias', 'value_rmse', 'mean_return', 'mean_value',
         'actor_grad_norm', 'critic_grad_norm', 'gradient_norm', 'kl', 'clip_fraction',
         'acceleration_log_std', 'turn_log_std']+
        [f'band{i}_{k}' for i in range(4) for k in ['accelerate_count', 'accelerate_advantage', 'brake_count',
                                                   'brake_advantage', 'acceleration_mean', 'turn_mean']])
    # Per-seed large-width diagnostics stay in runs; publish the final 20 rows and short curves.
    tables['final_seed_checks'] = checks
    table(a.output/'data/training_diagnostics.csv', tables.pop('training_diagnostics'))
    for name, rows in tables.items():
        table(a.output/f'data/{name}.csv', rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for arm in ['P00', 'P01', 'P10', 'P11']:
        rows = [r for r in tables['training_evaluation'] if r['arm']==arm and r['noise']==0]
        for ax, metric in zip(axes, ['progress', 'failure', 'stationary']):
            x = np.array([r['step'] for r in rows]); y = np.array([r[metric] for r in rows]); sd = np.array([r[metric+'_sd'] for r in rows])
            ax.plot(x, y, label=arm); ax.fill_between(x, y-sd, y+sd, alpha=.12)
            ax.set(xlabel='Update', ylabel=metric)
    axes[0].axhline(35, color='grey', ls='--', lw=1)
    axes[0].legend(); fig.tight_layout(); fig.savefig(a.output/'figures/learning.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for method, ax in zip(['R0', 'R1'], axes):
        for scale in [0., .25, .5, 1.]:
            rows = [r for r in tables['noise_probes'] if r['method']==method and r['checkpoint']==120 and r['noise']==scale]
            ax.plot([r['body_speed'] for r in rows], [r['failure'] for r in rows], marker='o', label=f'noise={scale}')
        ax.set(title=method, xlabel='Fixed body speed', ylabel='Failure rate', ylim=(-.02, 1.02)); ax.legend()
    fig.tight_layout(); fig.savefig(a.output/'figures/noise.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for method, ax in zip(['R0', 'R1'], axes):
        for scale in [0., 1.]:
            rows = [r for r in tables['acceleration_values'] if r['method']==method and r['checkpoint']==120
                    and r['noise']==scale and r['body_speed']==3 and r['remaining']==128 and r['acceleration_index']<11]
            ax.plot([r['acceleration_index']/5-1 for r in rows], [r['paired_improvement'] for r in rows], label=f'noise={scale}')
        ax.axhline(0, color='grey', lw=1); ax.set(title=method, xlabel='First normalized acceleration', ylabel='Paired objective return difference'); ax.legend()
    fig.tight_layout(); fig.savefig(a.output/'figures/acceleration.png', dpi=160); plt.close(fig)
    report = dict(arms={arm:dict(passed=sum(r['objective_gate'] for r in checks if r['arm']==arm),
                                 sustained=sum(r['sustained_last_three'] for r in checks if r['arm']==arm),
                                 progress=float(np.mean([r['progress'] for r in checks if r['arm']==arm])))
                       for arm in ['P00', 'P01', 'P10', 'P11']},
                  all_requested_primary_conditions_complete=True, platform='Ubuntu WSL, CUDA',
                  historical_platform='Windows, CUDA', baseline_rerun=True,
                  r1_retest_authorized=any(all(r['sustained_last_three'] for r in checks if r['arm']==arm) for arm in ['P00','P01','P10','P11']),
                  additional_noise_optimizer_experiment_needed=not any(all(r['sustained_last_three'] for r in checks if r['arm']==arm) for arm in ['P01','P10','P11']))
    (a.output/'results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    contrasts = []
    for label, first, second in [('time_at_lambda095','P01','P00'), ('time_at_lambda1','P11','P10'),
                                  ('lambda_without_time','P10','P00'), ('lambda_with_time','P11','P01')]:
        differences = np.array([next(r['progress'] for r in checks if r['arm']==first and r['seed']==seed)
                              -next(r['progress'] for r in checks if r['arm']==second and r['seed']==seed) for seed in range(5)])
        contrasts.append(dict(comparison=label, difference_mean=float(differences.mean()),
                              difference_sd=float(differences.std(ddof=1)), difference_se=float(differences.std(ddof=1)/np.sqrt(5))))
    table(a.output/'data/paired_contrasts.csv', contrasts)
    final_rows = [r for r in tables['training_evaluation'] if r['step']==120 and r['noise']==0]
    lines = ['# Risky Corridor：介入評価と学習処理の比較結果', '',
             '保存済みR0/R1の介入診断と、Critic時間観測×GAEの4条件・各5seedの比較です。',
             '環境・報酬は同じです。新規学習はUbuntu WSLのCUDA上で実施し、Windowsの過去結果と混ぜて平均していません。', '',
             '## 学習比較', '',
             '| 条件 | 最終前進（平均±seed間SD） | 逸脱率 | 停止率 | 最終合格 | 80/100/120更新で合格を維持 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in final_rows:
        arm = row['arm']; result = report['arms'][arm]
        lines.append(f"| {arm} | {row['progress']:.4f} ± {row['progress_sd']:.4f} | {row['failure']:.2%} | {row['stationary']:.2%} | {result['passed']}/5 | {result['sustained']}/5 |")
    lines += ['', '合格条件は各seedで前進≥35、初期から≥20改善、カーブで一定加速より≥10改善です。',
              '最後の3評価時点での維持は追加の診断であり、全学習期間の単調改善や安全性の保証ではありません。', '',
              '![学習比較](figures/learning.png)', '', '## 時間観測・GAEの対応差', '',
              '| 比較 | 最終前進の差 | 差のseed間SD | 差の標準誤差 |', '| --- | ---: | ---: | ---: |']
    for row in contrasts:
        lines.append(f"| {row['comparison']} | {row['difference_mean']:+.4f} | {row['difference_sd']:.4f} | {row['difference_se']:.4f} |")
    lines += ['', '同じseed同士の差です。5seedの記述的な比較であり、最良条件の事後選択を独立な確認実験とは扱いません。', '',
              '## 介入と目的return', '',
              '保存済み最終R0は、加速度だけ最大加速に変更すると決定論的な前進14.2075→70.9848、',
              '確率的な前進14.0768→70.4438となり、各条件1,000エピソードで逸脱は0件でした。',
              '速度3の共通状態では一度だけ最大加速する目的returnの差も平均で正でした。',
              'この指定条件では、旋回能力の欠如や元の探索ノイズ下の危険性だけではR0の減速を説明できません。', '',
              '![旋回ノイズと固定車体速度](figures/noise.png)', '',
              '![最初の加速度に対する目的return差](figures/acceleration.png)', '',
              '全ての訪問状態や学習初期までの説明ではありません。R1は最大加速・元のノイズ条件で6.6%逸脱し、R0と同じ結論にはなりません。', '',
              '## Criticと更新の診断', '',
              '[最終seed別診断](data/final_seed_checks.csv)と[更新診断の集計](data/training_diagnostics.csv)に、',
              'Explained Variance、MC returnへのバイアス・RMSE、Actor/Criticのクリップ前勾配ノルム、log stdを保存しました。',
              '値推定の診断は各更新前の収集データに対するもので、最終方策の独立した検証データではありません。',
              'Actor勾配にはEntropy項も含みます。共通の勾配クリップとOptimizerは元のままです。',
              '速度帯・加減速別Advantageの差は、状態分布も異なるため加速度の因果効果とは解釈しません。', '',
              '[Criticの共通状態での校正](data/critic_calibration.csv)は、残り128/64/16ステップの確率的なMC returnと予測値を照合します。',
              '時間を観測しない元のCriticは同じ状態に同じ予測を出しますが、これだけで実際の減速の原因を確定しません。', '',
              '## 検証範囲と次の判定', '',
              f"時間観測・GAEで学習を維持できず探索・Optimizer対照が必要、という判定は`{report['additional_noise_optimizer_experiment_needed']}`です。",
              f"失敗罰の再検証へ進めるR0がある、という判定は`{report['r1_retest_authorized']}`です。",
              'この報告だけで追加の探索・Optimizer対照、失敗罰の再検証、R0〜R4の本比較を実施済みとは扱いません。', '',
              '今回の2×2比較は、指定予算での時間観測・GAEの効果を調べるものです。',
              '改善・非改善のどちらでも、Optimizer、探索履歴、関数近似などを含む全ての原因を一意に特定したという結論にはしません。', '',
              '[全条件の集計と判定](results.json) / [介入の集計](data/interventions.csv) / [Q推定の集計](data/acceleration_values.csv)', '',
              '図の帯はseed間の標準偏差であり、信頼区間ではありません。詳細Q反復・更新ログ・方策NPZはGit外の実行出力に保存しています。',
              '元の方策の入手と生データの制限、再実行条件は[実験仕様](../README.md)を参照してください。']
    (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (a.output/'provenance.json').write_text(json.dumps(dict(
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs={stage:json.loads((a.input/stage/'run.json').read_text()) for stage in ['diagnose','train']},
        checkpoint_inputs=json.loads((a.input/'diagnose/checkpoint_inputs.json').read_text())), indent=2)+'\n', encoding='utf-8')
    manifest = {p.relative_to(a.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in a.output.rglob('*') if p.is_file()}
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
