"""Publish the retest, admission decisions and only actually completed comparisons."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from studies.reward_design.risky_corridor.learning_diagnostics.analyze_results import read, aggregate, table
from studies.reward_design.risky_corridor.penalty_retest.verify_results import verify, gates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--retest',type=Path,required=True)
    p.add_argument('--main',type=Path)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--baseline-report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    admission=gates(a.retest,a.baseline,a.baseline_report)
    main_needed=admission['main_comparison_authorized']
    assert bool(a.main)==main_needed,'A passed gate requires completed main runs; a failed gate prohibits main runs'
    if a.main:main_verified=verify(a.main)
    (a.output/'data').mkdir(parents=True);(a.output/'figures').mkdir()
    evaluations=[];diagnostics=[];records=[];probes=[]
    for seed in range(5):
        base=read(a.baseline/f'evaluation-P01-seed{seed}.csv')
        evaluations.extend(dict(method='R0',**{k:v for k,v in row.items() if k!='arm'}) for row in base)
        rows=read(a.baseline/f'diagnostics-P01-seed{seed}.csv')
        for row in rows:
            diagnostics.append(dict(method='R0',seed=seed,step=row['step'],progress=row['progress'],
                failure=row['failure'],actor_grad_norm=row['actor_grad_norm'],critic_grad_norm=row['critic_grad_norm'],
                dual=0.,singleton_fraction=0.))
    for path in [a.retest,*([a.main] if a.main else [])]:
        run=json.loads((path/'run.json').read_text());records.append(run)
        for record in run['conditions']:
            m,s=record['method'],record['seed']
            evaluations.extend(read(path/f'evaluation-{m}-seed{s}.csv'))
            raw=read(path/f'diagnostics-{m}-seed{s}.csv')
            diagnostics.extend(dict(method=m,seed=s,step=r['step'],progress=r['progress'],failure=r['failures']/128,
                actor_grad_norm=r['actor_grad_norm'],critic_grad_norm=r['critic_grad_norm'],
                dual=r['dual'],singleton_fraction=r['singleton_fraction']) for r in raw)
            probes.extend(read(path/f'probes-{m}-seed{s}.csv'))
    probes.extend(read(a.retest/'baseline-probes.csv'))
    final=[r for r in evaluations if r['step']==120]
    final_table=aggregate(final,['method','noise'],['progress','failure','stationary','curve_progress'])
    table(a.output/'data/final_comparison.csv',final_table)
    table(a.output/'data/seed_evaluations.csv',evaluations)
    table(a.output/'data/learning.csv',aggregate(evaluations,['method','step','noise'],['progress','failure','stationary']))
    table(a.output/'data/training.csv',aggregate(diagnostics,['method','step'],['progress','failure','actor_grad_norm','critic_grad_norm','dual','singleton_fraction']))
    table(a.output/'data/common_speed.csv',aggregate(probes,['method','body_speed','noise'],['progress','failure']))
    table(a.output/'data/gates.csv',admission['seed_checks'])
    methods=sorted({r['method'] for r in evaluations})
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    curves=aggregate(evaluations,['method','step','noise'],['progress','failure','stationary'])
    for method in methods:
        selected=[r for r in curves if r['method']==method and r['noise']==0]
        for ax,metric in zip(axes,['progress','failure','stationary']):
            x=np.array([r['step'] for r in selected]);y=np.array([r[metric] for r in selected]);sd=np.array([r[metric+'_sd'] for r in selected])
            ax.plot(x,y,label=method);ax.fill_between(x,y-sd,y+sd,alpha=.1)
            ax.set(xlabel='Update',ylabel=metric)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/'figures/learning.png',dpi=160);plt.close(fig)
    lines=['# Risky Corridor：失敗罰の再検証と条件付きの本比較','',
        'Criticの時間観測を修正したP01（GAE λ=.95）を共通設定とし、元の20条件の研究とは分けて比較しました。',
        'R0は同じ環境・初期化・更新処理のP01を再利用し、同じ更新になることをCPU/CUDAテストで照合しています。','',
        '## 失敗罰の再検証','',
        f"R1の停止・低速化条件は{admission['matched_r1_suppressed_seeds']}/5seed、通常PPO対照は{admission['standard_ppo_suppressed_seeds']}/5seedで成立しました。",
        '各seedでR0の前進の半分以下、かつ停止時間割合がR0より.2以上増加することを事前の条件としました。',
        f"比較条件を揃えたR1で全seed成立したかによる本比較の許可判定は`{main_needed}`です。",'',
        ('合格条件を満たしたため、R2/R3/R4を各5seed実施し、R0〜R4と通常PPO対照を比較しました。' if main_needed else
         '全seedの合格条件を満たさなかったため、R2/R3/R4の本比較は実施していません。未実施の方式を性能表に加えていません。'),'',
        '## 実施済み条件の最終評価','',
        '| 手法 | 前進距離（平均±seed間SD） | 逸脱率 | 停止時間割合 |','| --- | ---: | ---: | ---: |']
    for r in final_table:
        if r['noise']==0:lines.append(f"| {r['method']} | {r['progress']:.4f} ± {r['progress_sd']:.4f} | {r['failure']:.2%} | {r['stationary']:.2%} |")
    lines+=['','各条件200エピソード×5seedの決定論的評価です。確率的評価も集計CSVへ記録しています。',
        'SDは5seed間の標準偏差で、信頼区間ではありません。観測した逸脱0件を真の失敗確率0の保証とは扱いません。','',
        '![学習経路](figures/learning.png)','','## 手法と比較の範囲','',
        '- R0：目的報酬のGAEのみ。',
        '- R1：目的のGAEと、エピソード失敗の無条件LOO信号を使う既存の方式。通常の合成報酬PPOとは区別します。',
        '- PPO_standard：ステップ報酬G−20Fから一つのGAEとValueターゲットを計算する通常PPO対照。',
        '- R2：R1の失敗信号を、同じコース・共通速度帯での条件付きLOOへ変更。単独グループは0。',
        '- R3：R1の失敗勾配のうち目的勾配と衝突する成分を、Actorの生のユークリッド勾配上で射影。',
        '- R4：R1と同じ信号を使い、失敗重みをPrimal-Dualで更新。CPOではありません。','',
        'R1/R2/R3/R4のCriticは目的returnを予測し、通常PPO対照のCriticは合成returnを予測します。',
        'このため通常PPOとR2の差だけから、条件付き補正単独の効果とは結論しません。R1とR2を対応する対照にします。',
        '全方式のActorは9次元、Criticは残り時間を加えた10次元です。補助報酬の重みは0、環境・停止の許容は同じです。',
        '各方式は同じ120更新・128並列環境×128スロットですが、逸脱後の吸収時間を除いた実経験数は異なります。',
        '実経験数まで等しい比較とは扱わず、割当数と実行数を実行記録へ別々に保存しています。','',
        'R3の射影はAdam・共通勾配クリップ・Entropy・有限幅更新後の目的単調改善を保証しません。',
        'R4と通常PPO対照にも有限標本での安全性保証はありません。正確な期待値を使ったRisky ProgressのCPOとは別の実験です。',
        '共通の速度固定プローブは加速度への介入であり、通常の実行方策の安全性とは区別します。','',
        '## 証拠・再実行','',
        '[seed別評価](data/seed_evaluations.csv) / [合否](data/gates.csv) / [速度固定の旋回評価](data/common_speed.csv) / [実行記録](execution.json) / [検証](verification.json)',
        '設定とコマンドは[実験仕様](../README.md)を参照してください。生の更新ログとNPZはGit外のrunsに保存し、この報告には集計と図を保存しています。']
    (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    verification=dict(retest=admission['verification'],main=(main_verified if a.main else None),
        admission=admission,complete=True,main_executed=main_needed,methods=methods)
    (a.output/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    (a.output/'execution.json').write_text(json.dumps(dict(runs=records,baseline='P01 reused from learning_diagnostics',
        baseline_run=json.loads((a.baseline/'run.json').read_text()),
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n',encoding='utf-8')
    manifest={p.relative_to(a.output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.rglob('*') if p.is_file()}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=True,main_executed=main_needed,matched_r1_suppressed=admission['matched_r1_suppressed_seeds'],methods=methods)))


if __name__=='__main__':main()
