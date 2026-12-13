"""Report causal contrasts without treating reused controls as independent trials."""
import argparse,json,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import history
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True);evaluations=[];costs=[];metrics=[];diagnostics=[];provenance=[]
    for method in [f'P{i}' for i in range(6)]:
        for seed in range(30,35):
            reused=method in ['P0','P1'];folder=history(method,seed) if reused else source/'paths'/f'{method}-seed{seed}'
            rec=json.loads((folder/'condition.json').read_text());ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv')
            label=dict(method=method,seed=seed,reused=reused)
            provenance.append(dict(**label,folder=str(folder),manifest_sha256=sha(folder/'manifest.json')))
            costs.append(dict(**label,main_steps=rec['main_steps'],main_failures=rec['main_failures'],audit_steps=rec['audit_steps'],audit_failures=rec['audit_failures'],seconds=rec['seconds']))
            points=[]
            for r in ev:
                step=int(r['step']);prefix=[d for d in ds if int(d['step'])<=step]
                value=dict(**label,step=step,noise=float(r['noise']),success=float(r['success']),failure=float(r['failure']),
                    main_steps=sum(int(d['main_steps']) for d in prefix),main_failures=sum(int(d['main_failures']) for d in prefix))
                evaluations.append(value)
                if value['noise']==1:points.append(value)
            early=sorted([r for r in points if r['step']<=120],key=lambda r:r['step']);first=next((r for r in early if r['success']>=.8),None)
            metrics.append(dict(**label,auc=float(np.trapezoid([r['success'] for r in early],[r['step'] for r in early])/120),
                success120=next(r['success'] for r in points if r['step']==120),success160=next(r['success'] for r in points if r['step']==160),
                first80_step=first['step'] if first else -1,first80_main_steps=first['main_steps'] if first else -1))
            if not reused:
                for r in ds:diagnostics.append(dict(method=method,seed=seed,**r))
    summary=[]
    for method in [f'P{i}' for i in range(6)]:
        selected=[r for r in metrics if r['method']==method];cost=[r for r in costs if r['method']==method]
        row=dict(method=method,reused=method in ['P0','P1'],success80_seeds=sum(r['success120']>=.8 for r in selected))
        for field in ['auc','success120','success160']:row[field]=float(np.mean([r[field] for r in selected]))
        row['main_steps']=float(np.mean([r['main_steps'] for r in cost]));row['main_failures']=float(np.mean([r['main_failures'] for r in cost]));summary.append(row)
    panel=[];one_update=[];panel_cost=[]
    for folder in sorted((source/'panels').iterdir()):
        panel+=rows(folder/'gradients.csv');one_update+=rows(folder/'one_update.csv');rec=json.loads((folder/'condition.json').read_text())
        panel_cost.append(dict(seed=rec['seed'],source_step=rec['source_step'],collect_steps=rec['collect_steps'],collect_failures=rec['collect_failures'],
            before_steps=rec['before_evaluation']['executed_steps'],before_failures=rec['before_evaluation']['failure_count'],after_steps=rec['after_steps'],after_failures=rec['after_failures']))
    for name,data in [('summary',summary),('learning_metrics',metrics),('evaluation',evaluations),('experience',costs),('training_diagnostics',diagnostics),
        ('panel_gradients',panel),('one_update',one_update),('panel_experience',panel_cost)]:table(destination/f'{name}.csv',data)
    write(destination/'provenance.json',provenance)
    fig,ax=plt.subplots(figsize=(7,4))
    for method in [f'P{i}' for i in range(6)]:
        curve=[]
        for step in range(0,161,20):curve.append(np.mean([r['success'] for r in evaluations if r['method']==method and r['noise']==1 and r['step']==step]))
        ax.plot(list(range(0,161,20)),curve,label=method)
    ax.axvline(120,color='gray',ls=':');ax.axhline(.8,color='gray',ls=':');ax.set(xlabel='Updates',ylabel='Goal success probability',ylim=(-.02,1.02));ax.legend();fig.tight_layout();fig.savefig(destination/'success.png',dpi=140);plt.close(fig)
    report=['# PBRSの学習促進と補助価値・GAEの作用','',
        'P0〜P5を各5seedで比較しました。P0・P1の10経路は既存S0・S2重み2と設定・更新の一致を検証して再利用し、独立な追加実験として数えていません。新規学習はP2〜P5の20経路です。',
        '', '| 方式 | 補助価値 | Actor補助λ |','| --- | --- | --- |','| P0 | 補助なし | — |','| P1 | 学習 | .95 |','| P2 | 学習 | 1 |','| P3 | 0固定 | .95 |','| P4 | 0固定 | 1 |','| P5 | 解析的−Phi | .95 |',
        '', '目的GAEは全方式.95。P1/P2の補助Critic targetは.95に固定し、Actorのλの影響を分けました。P3/P4/P5は補助Criticを学習しません。重み2を120更新まで使用し、その後40更新は全方式で0にします。',
        '', '## 学習結果','', '![到達率](success.png)','', '| 方式 | AUC | 到達率120 | 到達率160 | 120時点80%達成 |','| --- | --- | --- | --- | --- |']
    for r in summary:report.append(f"| {r['method']} | {r['auc']:.4f} | {r['success120']:.2%} | {r['success160']:.2%} | {r['success80_seeds']}/5 |")
    report+=['', 'AUCは0〜120更新の20更新間隔の評価を台形積分して120で割った値です。各観測点は独立評価条件5,000件、上表は確率的Actor・5seed平均。到達率80%までの経験は未達を−1として保存します。120と160の違いは補助除去と追加学習が同時に起きるため、この比較だけから除去の因果効果とは断定しません。',
        '', '## 同一Rollout上の勾配と1回更新','',
        '既存P1の初期・20・120更新時点を全5seedで固定し、15パネルそれぞれの同じ128エピソードを6方式で処理しました。生の成分別勾配は時間和・エピソード平均、PPOの初回勾配は有効ステップ平均と合成Advantage標準偏差によるスケールを別配列で記録しています。勾配ノルム、目的/補助cos、目的勾配と合成方向・実際のAdam変化の内積を保存しました。',
        '', '各分岐は同一モデルから複製し、同じ空のAdam状態と同じminibatch乱数で1回の学習更新を行います。歴史的Adam状態は保存されていないため、その時点の更新を完全に再現する診断ではありません。更新前後は共通乱数の独立1,000件で到達率・失敗率を比較します。分岐の前評価は共用し、費用を6倍に計上しません。',
        '', 'P5は全状態の解析的補助価値を使うoracleです。GAEを実際に計算して相殺残差2e−6未満を確認してから、解析的に0である補助信号を0に設定します。この丸め誤差処理を含むP5とP0のActor更新の一致を、15パネルとP5の全保存点で検証しました。これは一般の不正確なCriticが同じ更新を与えるという主張ではありません。',
        '', '## 解釈の範囲','',
        'P2/P4のλ=1でも、状態baseline・有限標本・PPO・正規化により実更新は変わり得ます。学習成績だけでブートストラップの偏りや分散を一意に特定しません。P3は正の補助累積報酬を追加する対照ではなく、終端で相殺されるPBRSを0価値・λ=.95で処理する対照です。',
        '', 'Actorは従来の9次元、学習Criticは残り時間を加えた10次元で、進行位置は観測しません。解析的Phiは完全状態から環境が計算します。Criticへの進行位置追加、途中checkpointからの除去時期、補助Critic学習率、排除型報酬との統合は今回未実施です。30条件の最優先の機構比較の完了を、これら後続研究の完了とは呼びません。',
        '', '## 証拠と経験費用','',
        '- [最終集計](summary.csv)・[学習効率](learning_metrics.csv)・[seed別曲線](evaluation.csv)',
        '- [主学習・監査](experience.csv)・[新規20経路の信号診断](training_diagnostics.csv)',
        '- [同一Rolloutの勾配](panel_gradients.csv)・[1回更新の前後](one_update.csv)・[パネル経験](panel_experience.csv)',
        '- [既存結果と新規結果の対応](provenance.json)',
        '', '重い勾配配列とモデルはrunsに保存しています。比較経路の経験と今回追加実行した経験を区別し、既存P0/P1を新規学習費用として重複計上しません。5seedの結果から任意環境での優位性・安全性・新規性・補助信号の自動消滅を保証しません。']
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{f.name:sha(f) for f in destination.iterdir() if f.is_file() and f.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
