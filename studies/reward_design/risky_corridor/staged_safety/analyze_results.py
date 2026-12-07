"""Summarize staged learning without hiding restart, KL or experience costs."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.staged_safety.verify_results import verify,kl_gate
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.constrained_updates.analyze_results import summarize,wilson_upper
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write


def analyze(raw,output):
    output.mkdir(parents=True,exist_ok=False);scope=json.loads((raw/'scope.json').read_text())
    proofs={};evaluation=[];final=[];diagnostics=[];experience=[];records=[]
    for stage in scope['training_stages']:
        folder=raw/stage;proofs[stage]=verify(folder)
        for r in json.loads((folder/'conditions.json').read_text()):
            records.append(r);ev=rows(folder/r['evaluation_file']);evaluation+=ev
            for noise in [0.,1.]:
                initial=next(v for v in ev if int(v['post_step'])==0 and float(v['noise'])==noise)
                last=next(v for v in ev if int(v['post_step'])==60 and float(v['noise'])==noise)
                final.append(dict(**last,progress_change=float(last['progress'])-float(initial['progress']),
                    failure_change=float(last['failure'])-float(initial['failure']),
                    joint_pass=int(float(last['progress'])>=35 and int(last['failure_count'])<=.05*int(last['episodes'])),
                    wilson_upper95=wilson_upper(int(last['failure_count']),int(last['episodes']))))
            ds=rows(folder/r['diagnostics_file']);diagnostics+=ds
            prefix=r['source']
            experience.append(dict(method=r['method'],seed=r['seed'],origin=r['origin'],kl_limit=r['kl_limit'],
                pretraining_shared_checkpoint=prefix['checkpoint'],pretraining_executed_steps=prefix['pretraining_executed_steps'],
                pretraining_failures=prefix['pretraining_failures'],main_executed_steps=r['main_executed_steps'],main_failures=r['main_failures'],
                candidate_episodes=r['candidate_episodes'],candidate_executed_steps=r['candidate_executed_steps'],candidate_failures=r['candidate_failures'],
                learning_path_steps=prefix['pretraining_executed_steps']+r['main_executed_steps']+r['candidate_executed_steps'],
                stage2_new_steps=r['main_executed_steps']+r['candidate_executed_steps'],
                evaluation_episodes=sum(int(v['episodes']) for v in ev),evaluation_executed_steps=sum(int(v['executed_steps']) for v in ev)))
    proofs['probes']=verify(raw/'probes');proofs['historical']=verify(raw/'historical')
    historical=rows(raw/'historical/historical_evaluation.csv')
    summary=summarize(final,['method','origin','kl_limit','noise'],['progress','failure','progress_change','failure_change','joint_pass'])
    curves=summarize(evaluation,['method','origin','kl_limit','post_step','noise'],['progress','failure'])
    compact=summarize(diagnostics,['method','origin','kl_limit','post_step'],
        ['cost','goal_dot_delta','cost_dot_delta','accepted','recovery','accepted_kl','weight','acceleration_log_std','turn_log_std'])
    probes=rows(raw/'probes/probes.csv');courses=rows(raw/'probes/probe_courses.csv')
    probe_summary=summarize(probes,['method','origin','kl_limit','phase','body_speed','noise'],['progress','failure','center_deviation'])
    grouped={};safe=[]
    for r in probes:grouped.setdefault(tuple(r[k] for k in ['method','origin','kl_limit','phase','seed','noise']),[]).append(r)
    for identity,group in grouped.items():
        speeds=[float(r['body_speed']) for r in group if int(r['failure_count'])<=.05*int(r['episodes'])]
        safe.append(dict(zip(['method','origin','kl_limit','phase','seed','noise'],identity),
            safe_body_speed_point=max(speeds) if speeds else '',qualifying_grid_speeds=len(speeds)))
    comparisons=[]
    for method,cold in [('T1','A3'),('T2','A4'),('T3','A5'),('T5','A3'),('T6','A4'),('T7','A5')]:
        for noise in [0.,1.]:
            dp=[];df=[]
            for seed in range(5):
                warm=next(r for r in final if r['method']==method and float(r['kl_limit'])==.001 and int(r['seed'])==seed and float(r['noise'])==noise)
                old=next(r for r in historical if r['method']==cold and int(r['seed'])==seed and float(r['noise'])==noise)
                dp.append(float(warm['progress'])-float(old['progress']));df.append(float(warm['failure'])-float(old['failure']))
            comparisons.append(dict(warm_method=method,cold_method=cold,noise=noise,
                progress_difference=np.mean(dp),progress_difference_seed_se=np.std(dp,ddof=1)/np.sqrt(5),
                failure_difference=np.mean(df),failure_difference_seed_se=np.std(df,ddof=1)/np.sqrt(5)))
    for name,data in [('seed_results',final),('summary',summary),('evaluation',curves),('training_diagnostics',compact),
        ('experience',experience),('probes',probes),('probe_courses',courses),('probe_summary',probe_summary),
        ('safe_speed',safe),('historical',historical),('warm_cold_difference',comparisons)]:table(output/f'{name}.csv',data)
    write(output/'scope.json',scope);write(output/'gate.json',kl_gate(raw/'primary'));write(output/'verification.json',proofs)
    write(output/'provenance.json',{s:dict(run=json.loads((raw/s/'run.json').read_text()),manifest_sha256=sha(raw/s/'manifest.json'))
        for s in scope['training_stages']+['probes','historical']})
    write(output/'checkpoint_inputs.json',json.loads((raw/'probes/checkpoint_inputs.json').read_text()))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method in ['T0','T1','T2','T3','T4','T5','T6','T7','GR','GP']:
        selected=[r for r in curves if r['method']==method and float(r['kl_limit'])==.001 and float(r['noise'])==1]
        selected.sort(key=lambda r:float(r['post_step']))
        axes[0].plot([60+float(r['post_step']) for r in selected],[r['progress'] for r in selected],label=method)
        axes[1].plot([60+float(r['post_step']) for r in selected],[r['failure']*100 for r in selected],label=method)
    axes[0].set(xlabel='Total main-training updates',ylabel='Progress');axes[1].set(xlabel='Total main-training updates',ylabel='Failure (%)')
    axes[1].axhline(5,color='black',linestyle='--');axes[0].legend(ncol=2,fontsize=8)
    fig.tight_layout();fig.savefig(output/'learning.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for method in ['T2','T3','T6','T7','GR','GP']:
        selected=[r for r in summary if r['method']==method and float(r['noise'])==1];selected.sort(key=lambda r:float(r['kl_limit']))
        ax.plot([float(r['kl_limit']) for r in selected],[r['progress'] for r in selected],marker='o',label=method)
    ax.set(xscale='log',xlabel='KL cap',ylabel='Progress');ax.legend();fig.tight_layout();fig.savefig(output/'kl_comparison.png',dpi=150);plt.close(fig)
    report=['# 技能獲得後に安全制約へ切り替えるE1実験','',
        '既存のR0・P10の60更新checkpointを再利用し、全方式でActor/CriticのAdamを初期化して後半60更新を比較しました。事前学習の再実行はありません。既存の制約付き更新の数値処理は変更していません。',
        '', '## 60＋60更新の結果','',
        '| 手法 | 初期技能 | KL上限 | 前進距離 | 逸脱率 | 前進変化 | 前進35以上かつ逸脱≤5% |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for r in summary:
        if float(r['noise'])!=1:continue
        report.append(f"| {r['method']} | {r['origin']} | {float(r['kl_limit']):g} | {r['progress']:.3f} ± {r['progress_std']:.3f} | {r['failure']:.2%} | {r['progress_change']:+.3f} | {round(5*r['joint_pass'])}/5 |")
    report+=['', '確率的Actor、外乱σ=.8、各seed5,000エピソードの独立評価です。±はseed間標準偏差です。KL値はT0/T1/T4/T5には適用しないグループ識別値であり、PPOに同じ信頼領域を課した意味ではありません。',
        '', '![後半学習の変化](learning.png)','',
        'T0/T4はR0/P10の再開、T1/T5はPrimal-Dual、T2/T6はCPO型、T3/T7は実Adam更新への制約付き射影です。GR/GPは同じCPO型の目的GAE・経験的Fisher・CG・Critic処理からコスト制約だけを外した対照です。',
        '', '## KL上限の切り分け','',
        json.dumps(scope['kl_decision'],ensure_ascii=False),'',
        '事前の規則は、KL=.001のT2/T3/T6/T7のいずれかが全5seedで前進≥35かつ観測逸脱率≤5%を満たさない場合に、4方式とGR/GPのKL=.003/.01を追加することです。これは点推定による実行条件であり、安全保証や有意性検定ではありません。',
        '', '![KL上限の比較](kl_comparison.png)','', '## 未学習からの制約付き学習との比較','',
        '| 後半方式 | 初期からの対照 | 前進差 | 逸脱率差 |','| --- | --- | --- | --- |']
    for r in comparisons:
        if r['noise']==1:report.append(f"| {r['warm_method']} | {r['cold_method']} | {r['progress_difference']:+.3f} | {100*r['failure_difference']:+.2f}pt |")
    report+=['',
        '対照は過去のR0/P10・A3/A4/A5の120更新方策を同じ評価条件で測り直しました。冷開始A3/A4/A5とは最初の60更新の学習規則が異なります。過去のR0/P10はOptimizerを継続しているため、今回の再初期化したT0/T4と同一条件の継続学習ではありません。履歴対照であり新規の冷開始学習として数えません。',
        '', '## 同じ車体速度での旋回技能','',
        '事前学習10方策と各後半方策を、速度1/2/3/4.5/6、決定論的/確率的Actor、各1,000件で評価しました。速度を外部固定して加速度操作を無効化し、各ステップで速度一致を確認しています。中心偏差は生存中の有効ステップで平均します。',
        'safe_speed.csvは有限の5速度集合で観測失敗率≤5%となる最大車体速度を記録します。該当なしは空欄です。技能の連続速度全域・通常実行時の状態分布・真の安全性を保証する値ではありません。Actorの探索分散も異なるため、決定論的結果・log std・コース別結果も併記します。',
        '', '## 経験費用と検証','',
        'T0〜T7の40条件に、目的だけのKL対照10条件を加えました。追加KL対照を実施した場合は60条件を加えます。各経路の予算は事前60＋後半60ですが、CPO型・実更新射影は独立候補評価に追加経験を使います。experience.csvは主学習・候補評価・最終評価の経験と失敗数を分離し、等総経験数での優位性は主張しません。',
        '事前学習checkpointは複数経路で共有しており、経験費用の合計に共有prefixを重複して新規実行と数えてはいけません。重いdelta・gradient・checkpointはruns/に保持し、公開表は小さい集計です。',
        '候補評価は有限標本の点推定と局所近似に基づきます。元のCPOの保証、本実装の安全性、学習全体の安全性は同一ではありません。更新が全て棄却された場合も有効な否定的結果として検証します。',
        '', '- [seed別最終評価](seed_results.csv)・[集計](summary.csv)・[学習曲線データ](evaluation.csv)',
        '- [実更新診断](training_diagnostics.csv)・[経験費用](experience.csv)・[履歴対照との差](warm_cold_difference.csv)',
        '- [固定速度技能](probe_summary.csv)・[最大観測安全速度](safe_speed.csv)・[コース別技能](probe_courses.csv)',
        '- [検証](verification.json)・[入力記録](provenance.json)・[実施範囲](scope.json)',
        '', '技能に応じた自動切替や許容失敗率の自動変更は今回実装していません。まず固定60更新での切替と、その成立条件を検証する実験です。']
    (output/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(output/'manifest.json',{p.name:sha(p) for p in output.iterdir() if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
