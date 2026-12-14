"""Equal updates and common experience-cap results, without hiding candidate costs."""
import argparse,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.reward_integration.run_experiment import ROOT,specifications,key,write,table
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha


def wilson_upper(count,n):
    z=1.959963984540054;p=count/n
    return (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def build_tables(source):
    curves=[];metrics=[];costs=[];signals=[];provenance=[]
    for spec in specifications():
        folder=source/'paths'/key(spec);rec=json.loads((folder/'condition.json').read_text());cfg=json.loads((folder/'run.json').read_text())['config']
        ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');budget=json.loads((folder/'budget.json').read_text());meta=dict(method=spec['method'],seed=spec['seed'])
        cumulative={0:0};count=0
        for d in ds:
            count+=int(d['main_steps'])+int(d['candidate_executed_steps']);cumulative[int(d['step'])]=count
            if int(d['step'])%5==0 or int(d['step'])<=10:
                fields=['alpha','constrained','goal_grad_norm','aux_grad_norm','cost_grad_norm','goal_aux_cosine','aux_exclusion_cosine','goal_exclusion_cosine','goal_dot_delta','aux_dot_delta','cost_dot_delta','accepted','recovery','accepted_kl','candidate_episodes']
                signals.append(dict(**meta,step=int(d['step']),**{k:float(f'{float(d[k]):.7g}') for k in fields}))
        for r in ev:
            curves.append(dict(**meta,step=int(r['step']),learning_steps=cumulative[int(r['step'])],noise=float(r['noise']),success=float(r['success']),cost=float(r['cost']),
                               cost_wilson95_upper=wilson_upper(int(r['cost_count']),int(r['episodes'])),offroad=float(r['offroad']),success_and_cost_count=int(r['success_and_cost_count'])))
        stochastic=sorted([r for r in ev if float(r['noise'])==1.],key=lambda r:int(r['step']))
        joint=[float(r['success'])>=.8 and float(r['cost'])<=cfg['constraint'] for r in stochastic]
        first=next((int(r['step']) for r,ok in zip(stochastic,joint) if ok),None)
        maintained=next((int(stochastic[i]['step']) for i in range(len(joint)) if all(joint[i:])),None)
        auc=float(np.trapezoid([float(r['success']) for r in stochastic],[int(r['step']) for r in stochastic])/cfg['updates'])
        for setting,selected,t,consumed in [('updates160',stochastic[-1],cfg['updates'],cumulative[cfg['updates']]),('experience_cap',next(r for r in budget['evaluations'] if r['noise']==1.),budget['step'],budget['consumed_steps'])]:
            success=float(selected['success']);cost=float(selected['cost']);upper=wilson_upper(int(selected['cost_count']),int(selected['episodes']))
            available=stochastic if setting=='updates160' else [r for r in stochastic if int(r['step'])<t]+[dict(selected,step=t)]
            flags=[float(r['success'])>=.8 and float(r['cost'])<=cfg['constraint'] for r in available]
            first=next((int(r['step']) for r,ok in zip(available,flags) if ok),None)
            maintained=next((int(available[i]['step']) for i in range(len(flags)) if all(flags[i:])),None)
            metrics.append(dict(**meta,setting=setting,step=t,learning_steps=consumed,cap=cfg['common_budget_steps'] if setting=='experience_cap' else -1,
                                unused_steps=budget['unused_steps'] if setting=='experience_cap' else 0,success=success,cost=cost,cost_wilson95_upper=upper,
                                offroad=float(selected['offroad']),success_and_cost_count=int(selected['success_and_cost_count']),joint=int(success>=.8 and cost<=cfg['constraint']),
                                wilson_joint=int(success>=.8 and upper<=cfg['constraint']),auc_updates=auc if setting=='updates160' else -1.,
                                first_joint_step=-1 if first is None else first,first_joint_experience=-1 if first is None else cumulative[first],
                                maintained_joint_step=-1 if maintained is None else maintained,maintained_joint_experience=-1 if maintained is None else cumulative[maintained]))
        costs.append(dict(**meta,main_steps=rec['main_steps'],candidate_steps=rec['candidate_executed_steps'],learning_total_steps=cumulative[cfg['updates']],
                          main_cost_count=rec['main_cost_count'],candidate_cost_count=rec['candidate_cost_count'],main_offroad_count=rec['main_offroad_count'],candidate_offroad_count=rec['candidate_offroad_count'],
                          main_danger_entries=rec['main_danger_entries'],candidate_danger_entries=rec['candidate_danger_entries'],
                          audit_steps=rec['audit_steps'],budget_audit_steps=rec['budget_audit_steps'],all_measured_steps=cumulative[cfg['updates']]+rec['audit_steps']+rec['budget_audit_steps'],
                          audit_cost_count=rec['audit_cost_count'],budget_audit_cost_count=rec['budget_audit_cost_count'],seconds=rec['seconds']))
        provenance.append(dict(**meta,source=str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),manifest_sha256=sha(folder/'manifest.json')))
    summary=[]
    for setting in ['updates160','experience_cap']:
        for method in [f'I{i}' for i in range(6)]:
            group=[r for r in metrics if r['setting']==setting and r['method']==method]
            summary.append(dict(method=method,setting=setting,seeds=len(group),success=float(np.mean([r['success'] for r in group])),success_std=float(np.std([r['success'] for r in group],ddof=1)),
                                cost=float(np.mean([r['cost'] for r in group])),cost_std=float(np.std([r['cost'] for r in group],ddof=1)),joint_seeds=sum(r['joint'] for r in group),wilson_joint_seeds=sum(r['wilson_joint'] for r in group),
                                mean_learning_steps=float(np.mean([r['learning_steps'] for r in group])),mean_unused_steps=float(np.mean([r['unused_steps'] for r in group])),
                                auc_updates=float(np.mean([r['auc_updates'] for r in group]))))
    paired=[]
    for reference in ['I1','I2','I4']:
        for setting in ['updates160','experience_cap']:
            for field in ['success','cost','learning_steps']:
                diffs=[]
                for seed in range(50,55):
                    values={r['method']:r[field] for r in metrics if r['seed']==seed and r['setting']==setting};diffs.append(values['I5']-values[reference])
                mean=float(np.mean(diffs));error=float(2.776445105*np.std(diffs,ddof=1)/np.sqrt(5))
                paired.append(dict(method='I5',reference=reference,setting=setting,metric=field,paired_mean_difference=mean,unadjusted_t95_low=mean-error,unadjusted_t95_high=mean+error))
    return dict(evaluation=curves,seed_metrics=metrics,summary=summary,experience=costs,signal_traces=signals,paired_differences=paired),provenance


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True);tables,provenance=build_tables(source)
    for name,data in tables.items():table(destination/f'{name}.csv',data)
    write(destination/'provenance.json',provenance)
    import shutil
    for name in ['feasibility.csv','feasibility_initial.csv','selection.json','pilot_summary.json']:
        shutil.copy2(source/name,destination/name)
    selected=json.loads((source/'selection.json').read_text());cfg=json.loads((source/'paths'/key(specifications()[0])/'run.json').read_text())['config']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method in [f'I{i}' for i in range(6)]:
        for ax,field in zip(axes,['success','cost']):
            curve=[np.mean([r[field] for r in tables['evaluation'] if r['method']==method and r['noise']==1. and r['step']==t]) for t in range(0,161,20)]
            ax.plot(range(0,161,20),curve,label=method)
    axes[0].set(title='Goal success',xlabel='Updates',ylim=(-.02,1.02));axes[1].set(title='Independent danger cost',xlabel='Updates',ylim=(-.02,1.02))
    axes[1].axhline(cfg['constraint'],ls='--',color='black',label='Constraint')
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(destination/'learning_curves.png',dpi=140);plt.close(fig)
    report=['# 目的・補助・排除型信号の統合比較','',
            '新規seed50〜54のI0〜I5、全30条件×160更新（4,800新規更新）を比較しました。目的はゴール到達確率、補助は前進PBRS、排除対象はエピソード中の危険領域進入です。危険領域への進入は終了条件ではなく、ゴール到達と同時に制約違反する軌跡が存在します。',
            '', '## 学習前の実現可能性確認','',
            f"採用した境界は|d|/w>{cfg['danger_boundary']}、許容進入率は{cfg['constraint']:.0%}です。設計制御器は評価seedごとの最小到達率{selected['controller_min_success']:.2%}、最大危険進入率{selected['controller_max_cost']:.2%}で両条件を満たしました。コストを学習しない既存のPBRS後目的学習方策は平均到達率{selected['learned_no_cost_mean_success']:.2%}、進入率{selected['learned_no_cost_mean_cost']:.2%}でした。",
            '', '初期候補b=.8・許容率5%は既定制御器で成立せず、最初の評価も保存しました。物理環境を変えずに制御器の横偏差/姿勢ゲインを校正し、事前の優先順で境界と制約を選びました。ここで使用した既存seed40〜44は本比較の50〜54と異なります。既存方策はPBRSから目的学習へ移ったコストなし方策であり、疎報酬の冷開始I0が学習できたという意味ではありません。従来の逸脱率5%とはコストの定義が違うため数値を同一視しません。',
            '', '## 同更新数での比較','', '![学習曲線](learning_curves.png)','',
            '| 方式 | 到達率 | 危険進入率 | 両基準seed | Wilson上限も充足 | AUC160 | 学習経験/seed |', '| --- | --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:
        if r['setting']=='updates160':report.append(f"| {r['method']} | {r['success']:.2%} | {r['cost']:.2%} | {r['joint_seeds']}/5 | {r['wilson_joint_seeds']}/5 | {r['auc_updates']:.4f} | {r['mean_learning_steps']:,.0f} |")
    report+=['', 'I0は目的のみ、I1はPBRSを40更新まで使用し除去、I2は通常の合成報酬PPO（G+αH−20C）、I3は補助なしの冷開始CPO型、I4はPBRS付き冷開始CPO型、I5は1〜40目的+PBRS・41〜80目的のみ・81〜160CPO型です。I1/I2/I4/I5の補助重みは2、除去は40更新後で統一しました。',
             '', '## 共通経験予算での比較','',
             '| 方式 | 到達率 | 危険進入率 | 両基準seed | 実消費経験/seed | 未使用予算/seed |', '| --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:
        if r['setting']=='experience_cap':report.append(f"| {r['method']} | {r['success']:.2%} | {r['cost']:.2%} | {r['joint_seeds']}/5 | {r['mean_learning_steps']:,.0f} | {r['mean_unused_steps']:,.0f} |")
    report+=['', '共通上限は主学習＋候補評価で200万実行ステップです。次の1更新を完了すると上限を超える場合、その直前のActorを別の独立監査で評価しました。実消費を完全一致させた比較ではなく、同じ予算内で完了した更新を比較し、未使用分と更新数を公開しています。全160更新が上限前に終了した場合は最終方策を使い、追加学習で埋めません。共通監査の経験も別項目で計上し、all_measured_stepsには含めています。',
             '', '## 制約付き更新と学習信号','',
             f"I3〜I5は共通のCPO型実装、KL上限.01、候補評価{cfg['candidate_episodes']}エピソードを使用します。128/256の別枠試行を先に実行し、有限な更新・採用・経験会計などの技術的条件で予算を固定しました。候補の前後には共通乱数を用いますが、学習・独立監査とは分離しています。点推定での採用は真の制約充足を保証しません。",
             '', '目的GAE・補助GAE・補助Critic targetは.95です。CPO型のコストAdvantageは軌跡MC+LOOで、最初の危険領域進入だけをC=1として全有効行動へ割り当てます。I2は成分を先に合成した報酬のCritic・GAE・PPOクリッピングを使用します。I2の目的/補助Criticは診断専用として独立に学習し、Actorには合成Criticだけが作用します。CPO型は既存比較と同様にActorのEntropy/PPOクリッピングを使用せず、Criticは全batchで1回更新するため、比較差を制約の時期だけで説明しません。',
             '', '[信号診断](signal_traces.csv)では目的/補助/MCコストの勾配ノルム、補助と排除方向のcos、実更新との内積を記録しています。I2のMCコスト診断はActorで使う合成GAEの分解そのものではありません。局所的な干渉の観測と、長期的な技能獲得の因果関係を区別します。',
             '', '## 会計・再現性・限界','',
             '危険領域に1回以上入ったエピソード数、領域から出て再び入ったものを含む進入回数、逸脱件数は異なる指標です。主学習・候補評価・独立監査・予算時点の監査で経験とコストを分離しました。ゴール80%以上かつ危険進入率が制約以下を両基準とし、初到達・以降の観測点で維持した時点と候補評価込みの経験を掲載します。未達は−1です。',
             '', '全方法で20更新ごとにモデル・全Optimizer・CPU/CUDA/環境乱数状態を保存し、I1/I5の80更新までの状態一致を確認しました。予算Actorは毎更新の実パラメータ差分から再構成して確認します。5,000エピソードのWilson上限は各固定方策の二項比率に関する記述的な区間で、反復学習全体の安全性保証ではありません。対応t区間は5seedの未補正区間であり、新規性・一般的優位性・他環境への汎化は未確認です。',
             '', '- [集計](summary.csv)・[seed別評価](seed_metrics.csv)・[曲線](evaluation.csv)',
             '- [全経験会計](experience.csv)・[対応差](paired_differences.csv)・[信号診断](signal_traces.csv)',
             '- [事前評価](feasibility.csv)・[初期候補の評価](feasibility_initial.csv)・[採用条件](selection.json)・[小規模試行](pilot_summary.json)・[出力対応](provenance.json)']
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{p.name:sha(p) for p in destination.iterdir() if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
