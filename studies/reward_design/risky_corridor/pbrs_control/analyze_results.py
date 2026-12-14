"""Compact contrast tables; complete per-update arrays remain in runs."""
import argparse,json,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.pbrs_control.run_experiment import key
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import history
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True);evaluations=[];costs=[];first_success=[];signals=[];provenance=[]
    for folder in sorted((source/'paths').iterdir()):
        rec=json.loads((folder/'condition.json').read_text());spec=rec['spec'];tag=spec['tag'];seed=spec['seed'];ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv')
        prefix=[];prefix_ev=[]
        if spec['parent']:
            parent=source/'paths'/f"{spec['parent']}-seed{seed}"
            prefix=[d for d in rows(parent/'diagnostics.csv') if int(d['step'])<=spec['resume_step']]
            prefix_ev=[r for r in rows(parent/'evaluation.csv') if int(r['step'])<spec['resume_step']]
        all_ds=prefix+ds
        first=next((d for d in all_ds if int(d['main_successes'])>0),None)
        before=[d for d in all_ds if first is None or int(d['step'])<=int(first['step'])]
        first_success.append(dict(tag=tag,seed=seed,first_step=int(first['step']) if first else -1,experience_to_first=sum(int(d['main_steps']) for d in before),
            mean_value_rmse=float(np.mean([float(d['value_rmse']) for d in before])),mean_aux_adv_std=float(np.mean([float(d['aux_adv_std']) for d in before])),
            mean_aux_grad_norm=float(np.mean([float(d['aux_grad_norm']) for d in before]))))
        costs.append(dict(tag=tag,seed=seed,reused=False,executed_updates=rec['executed_updates'],executed_main_steps=rec['main_steps'],executed_failures=rec['main_failures'],
            effective_main_steps=rec['main_steps']+sum(int(d['main_steps']) for d in prefix),effective_failures=rec['main_failures']+sum(int(d['main_failures']) for d in prefix),
            audit_steps=rec['audit_steps'],audit_failures=rec['audit_failures'],seconds=rec['seconds']))
        for r in prefix_ev+ev:evaluations.append(dict(tag=tag,seed=seed,step=int(r['step']),noise=float(r['noise']),success=float(r['success']),failure=float(r['failure'])))
        # Every fifth update plus first-success neighbors; dense per-update traces remain raw.
        for d in ds:
            t=int(d['step'])
            if t==rec['from_step']+1 or t%5==0 or first is not None and abs(t-int(first['step']))<=2:
                fields=['value_rmse','aux_adv_std','goal_grad_norm','aux_grad_norm','goal_aux_dot','goal_dot_delta','alpha','rho','main_successes']
                signals.append(dict(tag=tag,seed=seed,step=t,**{k:float(f"{float(d[k]):.7g}") for k in fields}))
        provenance.append(dict(tag=tag,seed=seed,source=folder.name,spec=spec,manifest_sha256=sha(folder/'manifest.json')))
    for seed in range(30,35):
        folder=history('P0',seed);rec=json.loads((folder/'condition.json').read_text())
        costs.append(dict(tag='V0',seed=seed,reused=True,executed_updates=0,executed_main_steps=0,executed_failures=0,effective_main_steps=rec['main_steps'],effective_failures=rec['main_failures'],audit_steps=0,audit_failures=0,seconds=0.))
        for r in rows(folder/'evaluation.csv'):evaluations.append(dict(tag='V0',seed=seed,step=int(r['step']),noise=float(r['noise']),success=float(r['success']),failure=float(r['failure'])))
    summary=[]
    for tag in sorted({r['tag'] for r in evaluations}):
        for step in [120,160]:
            vs=[r for r in evaluations if r['tag']==tag and r['step']==step and r['noise']==1]
            if not vs:continue
            auc=[]
            for seed in range(30,35):
                curve=sorted([r for r in evaluations if r['tag']==tag and r['seed']==seed and r['noise']==1 and r['step']<=120],key=lambda r:r['step'])
                auc.append(float(np.trapezoid([r['success'] for r in curve],[r['step'] for r in curve])/120))
            summary.append(dict(tag=tag,step=step,success=float(np.mean([r['success'] for r in vs])),success_std=float(np.std([r['success'] for r in vs],ddof=1)),
                failure=float(np.mean([r['failure'] for r in vs])),success80_seeds=sum(r['success']>=.8 for r in vs),auc=float(np.mean(auc))))
    for name,data in [('summary',summary),('evaluation',evaluations),('experience',costs),('first_success',first_success),('signal_traces',signals)]:table(destination/f'{name}.csv',data)
    write(destination/'provenance.json',provenance)
    aliases=dict(V1='L3',rho_linear='linear',alpha_effective_one='rho-half',notes='Aliases are the same trajectory, not independent experiments')
    write(destination/'aliases.json',aliases)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,tags,title in [(axes[0],['V0','L3','V2','V3','VG','VH'],'Critic observation'),(axes[1],[f'L{i}' for i in range(6)],'Auxiliary critic learning rate')]:
        for tag in tags:
            curve=[]
            for t in range(0,161,20):curve.append(np.mean([r['success'] for r in evaluations if r['tag']==tag and r['noise']==1 and r['step']==t]))
            ax.plot(list(range(0,161,20)),curve,label=tag)
        ax.set(title=title,xlabel='Updates',ylabel='Goal success',ylim=(-.02,1.02));ax.legend()
    fig.tight_layout();fig.savefig(destination/'contrasts.png',dpi=140);plt.close(fig)
    report=['# PBRSの観測情報・補助Critic学習速度・信号制御','',
        '具体的な3実験を比較しました。目的Criticと補助Criticの進行位置を分離した追加観測、補助Optimizerのみの学習率、160更新の補助維持・線形減衰・途中除去を扱います。Actorは常に9次元です。',
        '', '## 最終評価','', '![比較](contrasts.png)','', '| 経路 | 到達率120 | 到達率160 | 160時点80%達成seed | AUC |','| --- | --- | --- | --- | --- |']
    for tag in sorted({r['tag'] for r in summary}):
        a=next(r for r in summary if r['tag']==tag and r['step']==120);b=next(r for r in summary if r['tag']==tag and r['step']==160)
        report.append(f"| {tag} | {a['success']:.2%} | {b['success']:.2%} | {b['success80_seeds']}/5 | {a['auc']:.4f} |")
    report+=['', 'V0は補助なし・位置なし、V1=L3はPBRS・位置なし、V2は補助なし・目的Critic位置あり、V3は両Critic位置あり、VG/VHは目的/補助の一方だけに位置を与えます。初期の追加入力重みは0で、初期関数とActorの乱数を保持します。',
        '', 'L0〜L5は補助学習率の倍率0/.1/.3/1/3/10です。目的Critic・Actorは3e−4、補助Criticだけ別Adamです。L0/L3の120更新までを旧P3/P1とテンソル比較しました。その後は補助を維持するので、旧121更新以降の補助除去条件とは異なります。位置追加・学習率比較の主条件は全160更新で補助を維持しています。',
        '', '## 成功経験前の信号と相殺','',
        '[最初の成功まで](first_success.csv)は、最初の成功を含む学習batchまでの経験・価値RMSE・Advantage標準偏差・補助勾配を記録します。成功なしは−1で、全期間の平均です。[信号経路](signal_traces.csv)は5更新間隔と初回成功近傍を掲載し、完全な毎更新ログ・勾配・実Adam差分はrunsに保存しています。生の時間和・エピソード平均の勾配と、正規化・PPO・Adam後の更新を同一視しません。',
        '', '## 維持・途中除去・明示的信号制御','',
        'PBRSと前進増分(S1)の重み2について、160更新維持、120更新までの線形減衰、20/40/60/80/120更新後の除去を比較しました。half-always/half-remove120はPBRS重み.5の全5seedの維持と除去対照であり、seed34だけを選んだ比較ではありません。',
        '', 'rho-halfはrho=.5の混合補助信号です。混合価値Vtilde=−(1−rho)Phi+rhoVhatによるGAEがrho倍になることを数値検証しました。linearはrhoを各Rollout内で固定して減衰する場合の実効重みalpha*rhoと同じ数式のため、同じ経路にrho_linearの別名を付け、独立実験として重複計上しません。学習率調整の優位性は固定/線形の成績との比較で判断し、単に相殺が起きたことから自動制御成功とは呼びません。',
        '', '## 継続と経験会計','',
        '過去のcheckpointにはOptimizer・乱数状態がないため、共通prefixを再実行して120更新までの一致を検証し、その再実行費用を計上しました。今回は20更新ごとに全Optimizer・CPU/CUDA乱数・環境/外乱Generator状態を保存し、suffixはその状態を復元します。再開の数値テストは同じ重みスケジュールで最終全テンソルが一致することを確認しています。',
        '', '[経験費用](experience.csv)のexecutedは今回実行したsuffixだけ、effectiveは共通prefixを含む1経路の費用です。共通prefixを各suffixの実行費用へ重複加算しません。V0の既存5経路は新規学習として数えません。学習中と監査中の失敗・経験も分離しています。',
        '', '## 範囲と限界','',
        '5seedと同一の疎報酬環境の結果です。価値誤差→補助信号→勾配→成功の時系列が観測されても、それだけで因果媒介や任意条件での同期を証明しません。Criticは時間と必要に応じて進行位置を観測し、Actorは位置を観測しません。ゴール到達後の継続はなく、Phiはすべての終端で0です。補助GAEのlambda追加探索、報酬3成分の統合、CarRacing・G1への適用は未実施です。',
        '', '- [集計](summary.csv)・[seed別曲線](evaluation.csv)・[経験会計](experience.csv)',
        '- [初回成功](first_success.csv)・[信号経路](signal_traces.csv)・[経路の別名](aliases.json)・[入力/出力対応](provenance.json)']
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{f.name:sha(f) for f in destination.iterdir() if f.is_file() and f.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
