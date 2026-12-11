"""Sparse-goal evaluation; no progress-maximization success criterion is reused."""
import argparse,json,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True)
    admitted=json.loads((source/'feasibility/admission.json').read_text())['feasible']
    feasibility=rows(source/'feasibility/feasibility.csv');table(destination/'feasibility.csv',feasibility)
    write(destination/'admission.json',dict(feasible=admitted,criterion='One common controller speed has success>=.8 on all5seeds'))
    report=['# 疎なゴール報酬と補助報酬の成立条件','',
        '目的は128ステップ以内・コース上で進行位置60へ到達する確率です。従来の前進距離最大化とは別タスクです。ゴールと逸脱が同時なら逸脱を優先し、成功は各エピソードで一度だけ与えます。',
        '', '## 実現可能性','',f'設計制御器の事前判定：{admitted}。速度4.5/5/6、各5seed×5,000件で、同じ速度が全seedで到達率80%以上となることを学習実行の条件としました。',
        '', '[設計制御器の評価](feasibility.csv)の経験は主学習に混ぜません。']
    provenance=[]
    if admitted:
        values=[];traces=[];costs=[];metrics=[]
        for folder in sorted((source/'paths').iterdir()):
            rec=json.loads((folder/'condition.json').read_text());ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv')
            label=dict(method=rec['method'],weight=rec['initial_weight'],seed=rec['seed'])
            provenance.append(dict(**label,path=folder.name,manifest_sha256=sha(folder/'manifest.json')))
            costs.append(dict(**label,main_steps=rec['main_steps'],main_failures=rec['main_failures'],main_successes=rec['main_successes'],
                audit_steps=rec['audit_steps'],audit_failures=rec['audit_failures'],seconds=rec['seconds']))
            for r in ev:
                step=int(r['step']);prefix=[d for d in ds if int(d['step'])<=step]
                values.append(dict(**label,step=step,noise=float(r['noise']),success=float(r['success']),failure=float(r['failure']),progress=float(r['progress']),
                    auxiliary=float(r['auxiliary']),pbrs_residual=float(r['max_auxiliary_residual']),
                    main_steps=sum(int(d['main_steps']) for d in prefix),main_failures=sum(int(d['main_failures']) for d in prefix)))
            for r in ds:traces.append(dict(**label,**{k:float(r[k]) for k in ['step','alpha','main_steps','main_failures','main_successes','pbrs_residual',
                'goal_value_mc_rmse','auxiliary_value_mc_rmse','combined_value_mc_rmse','goal_advantage_variance','combined_advantage_variance','scale','delta_norm']}))
            points=sorted([r for r in values if all(r[k]==label[k] for k in label) and r['noise']==1],key=lambda r:r['step'])
            early=[r for r in points if r['step']<=120];first=next((r for r in early if r['success']>=.8),None)
            sustained=next((r for i,r in enumerate(early) if r['success']>=.8 and all(v['success']>=.8 for v in early[i:])),None)
            final=next(r for r in points if r['step']==120);retained=next(r for r in points if r['step']==160)
            metrics.append(dict(**label,auc=float(np.trapezoid([r['success'] for r in early],[r['step'] for r in early])/120),
                first80_step=first['step'] if first else -1,first80_main_steps=first['main_steps'] if first else -1,
                sustained80_step=sustained['step'] if sustained else -1,sustained80_main_steps=sustained['main_steps'] if sustained else -1,
                success120=final['success'],success160=retained['success'],retention_change=retained['success']-final['success']))
        groups=collections.defaultdict(list)
        for r in values:groups[tuple(r[k] for k in ['method','weight','step','noise'])].append(r)
        summary=[]
        for key,vs in groups.items():
            s=dict(zip(['method','weight','step','noise'],key));s['seeds']=len(vs)
            for field in ['success','failure','progress','auxiliary','main_steps','main_failures']:
                s[field]=float(np.mean([v[field] for v in vs]));s[field+'_std']=float(np.std([v[field] for v in vs],ddof=1)) if len(vs)>1 else 0.
            s['success80_seeds']=sum(v['success']>=.8 for v in vs);summary.append(s)
        differences=[];rng=np.random.default_rng(61001)
        for method,weight in sorted({(r['method'],r['weight']) for r in metrics if r['method']!='S0'}):
            for metric in ['auc','success120','success160']:
                d=np.array([r[metric]-next(b[metric] for b in metrics if b['method']=='S0' and b['seed']==r['seed']) for r in metrics if (r['method'],r['weight'])==(method,weight)])
                bs=rng.choice(d,(10000,len(d)),replace=True).mean(1)
                differences.append(dict(method=method,weight=weight,metric=metric,mean_difference=float(d.mean()),low=float(np.quantile(bs,.025)),high=float(np.quantile(bs,.975))))
        for name,data in [('seed_results',values),('summary',summary),('experience',costs),('training_diagnostics',traces),('learning_metrics',metrics),('paired_differences',differences)]:table(destination/f'{name}.csv',data)
        fig,ax=plt.subplots(figsize=(7,4))
        for method,weight in sorted({(r['method'],r['weight']) for r in summary}):
            curve=sorted([r for r in summary if (r['method'],r['weight'],r['noise'])==(method,weight,1)],key=lambda r:r['step'])
            ax.plot([r['step'] for r in curve],[r['success'] for r in curve],label=f'{method} weight={weight:g}')
        ax.axhline(.8,ls=':',color='gray');ax.axvline(120,ls=':',color='gray');ax.set(xlabel='Updates',ylabel='Goal success probability',ylim=(-.02,1.02));ax.legend();fig.tight_layout();fig.savefig(destination/'success.png',dpi=140);plt.close(fig)
        report+=['', '## 学習結果','', '![ゴール到達率](success.png)','',
            '| 方式 | 重み | AUC | 到達率120 | 到達率160 | 120時点80%達成seed |','| --- | --- | --- | --- | --- | --- |']
        for method,weight in sorted({(r['method'],r['weight']) for r in metrics}):
            selected=[r for r in metrics if (r['method'],r['weight'])==(method,weight)]
            report.append(f"| {method} | {weight} | {np.mean([r['auc'] for r in selected]):.4f} | {np.mean([r['success120'] for r in selected]):.2%} | {np.mean([r['success160'] for r in selected]):.2%} | {sum(r['success120']>=.8 for r in selected)}/5 |")
        report+=['', 'AUCは0〜120更新の確率的Actor到達率を20更新ごとに台形積分し120で除した値です。初回80%と以降の観測点で維持した時点までの主学習経験を別表に記録します。未達は−1であり、評価していない更新の達成時刻ではありません。全方式で121〜160更新は補助重み0、Optimizerは継続します。',
            '', '- [seed別評価](seed_results.csv)・[集計](summary.csv)・[到達時刻と維持](learning_metrics.csv)',
            '- [主学習と監査の費用](experience.csv)・[Critic誤差とAdvantage分散](training_diagnostics.csv)・[H0との差ではなくS0との差](paired_differences.csv)']
    else:report+=['', '事前の実現可能性条件を満たさなかったため30経路の学習は未実施です。設定を変えて合格したことにはせず、この条件の否定的結果として残します。']
    write(destination/'provenance.json',provenance)
    report+=['', '## 理論と測定の区別','',
        'S0補助なし、S1はΔs/60、S2はPhi(next)−Phi(now)、S3は−(d/w)²/128です。Phi=clip(s/60,0,1)、すべての終端でPhi=0です。S2は生存ステップの補助と終端の負補正が相殺され、初期s=0からの全軌跡で補助合計0となることを学習・評価の両方で検証します。S1は未到達の前進にも軌跡評価を与えるため、元のゴール到達目的を変更し得ます。',
        '', '固定した重み、初期分布、終端補正のもとでPBRSは最適方策を保存します。これは学習高速化の保証ではありません。正確な値関数の変換Vprime=V−alphaPhiではAdvantageとTD誤差が一致することを数値試験しました。実際には成分別Criticの近似誤差・初期化・GAE・有限標本・正規化・PPOが更新を変えます。',
        '', '既存の9次元Actor観測・残り時間を加えた10次元Criticを保持しています。観測には絶対進行位置がないため、疎なゴールタスクの完全なMarkov状態をNNが観測しているとは仮定しません。ポテンシャルは環境の進行位置から計算し、追加のActor入力にはしません。この観測制限とCritic誤差を分離した証明や、任意方策での学習高速化は今回の結果から主張できません。',
        '', '成分別CriticでGAEを推定し、合成AdvantageにPPOクリップを適用します。合成Criticとの追加比較や自動重み調整は今回未実施です。単にS2の累積補助が0というだけでNN更新まで同一とは結論しません。5seedの対応差bootstrap区間は探索的で、多重比較調整・大域的最適性・安全性・既存研究に対する新規性を保証しません。',
        '', '[Ng, Harada, Russell (1999), Policy invariance under reward transformations](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)をPBRSの原典として参照しました。今回の有限ホライズン終端処理は上記条件を明示して検証しています。',
        '', '## 実行費用と範囲','',
        '主学習中の成功・失敗と独立監査中の成功・失敗は区別します。事前の実現可能性・短い試行も主比較とは別費用です。S0が一度も成功しない場合も除外しません。H4/H5、条件付き補正、排除型報酬、G1への適用は対象外です。',
        '', '[入力と出力の対応](provenance.json)を保存し、モデルと軌跡・差分配列はrunsに保持します。']
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{f.name:sha(f) for f in destination.iterdir() if f.is_file() and f.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
