"""Keep weight selection, independent confirmation and seed51 diagnosis separate."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.skill_gated_updates.run_experiment import ROOT,specifications,preliminary_specs,key,old_path,algorithmic,write,table
from studies.reward_design.risky_corridor.reward_integration.analyze_results import wilson_upper
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha


def select_penalties(source):
    records=[]
    for spec in preliminary_specs():
        folder=source/'preliminary'/key(spec);rec=json.loads((folder/'condition.json').read_text())
        r=next(r for r in rows(folder/'evaluation.csv') if int(r['step'])==160 and float(r['noise'])==1.)
        cfg=json.loads((folder/'run.json').read_text())['config']
        records.append(dict(**spec,success=float(r['success']),cost=float(r['cost']),safe_goal=float(r['success'])-int(r['success_and_cost_count'])/int(r['episodes']),
                            joint=int(float(r['success'])>=.8 and float(r['cost'])<=cfg['constraint']),
                            executed_learning_steps=rec['executed_learning_steps'],effective_learning_steps=rec['effective_learning_steps'],manifest_sha256=sha(folder/'manifest.json')))
    groups=[];chosen={}
    for method in ['J2','J3']:
        alternatives=[]
        for weight in [1.,5.,10.,20.]:
            rs=[r for r in records if r['method']==method and r['penalty']==weight]
            assert len(rs)==3
            value=dict(method=method,penalty=weight,joint_seeds=sum(r['joint'] for r in rs),mean_safe_goal=float(np.mean([r['safe_goal'] for r in rs])),
                       mean_success=float(np.mean([r['success'] for r in rs])),mean_cost=float(np.mean([r['cost'] for r in rs])))
            groups.append(value);alternatives.append(value)
        best=max(alternatives,key=lambda r:(r['joint_seeds'],r['mean_safe_goal'],r['mean_success'],-r['mean_cost'],-r['penalty']))
        chosen['mc_weight' if method=='J2' else 'standard_weight']=best['penalty']
    return dict(**chosen,conditions=24,selection_seeds=[50,52,53],rule='max(joint_seeds,mean_safe_goal,mean_success,-mean_cost,-penalty)',scores=groups),records


def build_tables(source):
    curves=[];metrics=[];costs=[];traces=[];decisions=[];provenance=[]
    for spec in specifications(True):
        reused=spec['method']=='J0' and spec['cohort']=='diagnostic'
        folder=old_path(51) if reused else source/'paths'/key(spec)
        rec=json.loads((folder/'condition.json').read_text());cfg=json.loads((folder/'run.json').read_text())['config']
        ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');budget=json.loads((folder/'budget.json').read_text());meta=dict(method=spec['method'],seed=spec['seed'],cohort=spec['cohort'])
        cumulative={0:0};count=0
        for d in ds:
            t=int(d['step']);count+=algorithmic(d);cumulative[t]=count
            if t%5==0 or t<=10:
                fields=['alpha','goal_grad_norm','aux_grad_norm','cost_grad_norm','goal_dot_delta','aux_dot_delta','cost_dot_delta','accepted_kl','candidate_episodes']
                traces.append(dict(**meta,step=t,mode=d.get('mode','cpo' if t>=81 else 'ppo'),beta_used=float(d.get('beta_used',0)),beta_next=float(d.get('beta_next',0)),
                                   remove_step=int(d.get('remove_step',40)),ready_step=int(d.get('ready_step',80)),decision_episodes=int(d.get('decision_episodes',0)),
                                   **{k:float(f'{float(d[k]):.7g}') for k in fields}))
        for r in ev:curves.append(dict(**meta,step=int(r['step']),learning_steps=cumulative[int(r['step'])],noise=float(r['noise']),success=float(r['success']),cost=float(r['cost']),
                                      safe_goal=float(r['success'])-int(r['success_and_cost_count'])/int(r['episodes'])))
        if (folder/'decisions.csv').exists():
            for r in rows(folder/'decisions.csv'):decisions.append(dict(**meta,completed_updates=int(r['completed_updates']),episodes=int(r['episodes']),success=float(r['success']),ready=r['ready']=='True',executed_steps=int(r['executed_steps'])))
        state=rec.get('final_gate_state',dict(remove_step=40,ready_step=80,beta=0.))
        stochastic=sorted([r for r in ev if float(r['noise'])==1.],key=lambda r:int(r['step']))
        auc=float(np.trapezoid([float(r['success']) for r in stochastic],[int(r['step']) for r in stochastic])/160)
        for setting,r,t,consumed in [('updates160',stochastic[-1],160,cumulative[160]),('experience_cap',next(r for r in budget['evaluations'] if r['noise']==1.),budget['step'],budget['consumed_steps'])]:
            available=stochastic if setting=='updates160' else [r for r in stochastic if int(r['step'])<t]+[dict(r,step=t)]
            flags=[float(x['success'])>=.8 and float(x['cost'])<=cfg['constraint'] for x in available]
            first=next((int(x['step']) for x,ok in zip(available,flags) if ok),None)
            maintained=next((int(available[i]['step']) for i in range(len(flags)) if all(flags[i:])),None)
            upper=wilson_upper(int(r['cost_count']),int(r['episodes']))
            metrics.append(dict(**meta,setting=setting,step=t,success=float(r['success']),cost=float(r['cost']),safe_goal=float(r['success'])-int(r['success_and_cost_count'])/int(r['episodes']),
                                cost_wilson95_upper=upper,joint=int(float(r['success'])>=.8 and float(r['cost'])<=cfg['constraint']),wilson_joint=int(float(r['success'])>=.8 and upper<=cfg['constraint']),
                                learning_steps=consumed,unused_steps=budget['unused_steps'] if setting=='experience_cap' else 0,auc_updates=auc if setting=='updates160' else -1.,
                                remove_step=-1 if state['remove_step'] is None else state['remove_step'],ready_step=-1 if state['ready_step'] is None else state['ready_step'],final_beta=state['beta'],
                                first_joint_step=-1 if first is None else first,first_joint_experience=-1 if first is None else cumulative[first],
                                maintained_joint_step=-1 if maintained is None else maintained,maintained_joint_experience=-1 if maintained is None else cumulative[maintained]))
        main=rec['main_steps'];candidate=rec['candidate_executed_steps'];decision=rec.get('decision_executed_steps',0)
        costs.append(dict(**meta,reused=reused,new_executed_updates=0 if reused else rec['executed_updates'],new_executed_learning_steps=0 if reused else main+candidate+decision,
                          main_steps=main,candidate_steps=candidate,decision_steps=decision,learning_total_steps=main+candidate+decision,
                          main_cost_count=rec['main_cost_count'],candidate_cost_count=rec['candidate_cost_count'],decision_cost_count=rec.get('decision_cost_count',0),
                          main_offroad_count=rec['main_offroad_count'],candidate_offroad_count=rec['candidate_offroad_count'],decision_offroad_count=rec.get('decision_offroad_count',0),
                          main_danger_entries=rec['main_danger_entries'],candidate_danger_entries=rec['candidate_danger_entries'],decision_danger_entries=rec.get('decision_danger_entries',0),
                          audit_steps=rec['audit_steps'],budget_audit_steps=rec['budget_audit_steps'],all_measured_steps=main+candidate+decision+rec['audit_steps']+rec['budget_audit_steps']))
        provenance.append(dict(**meta,reused=reused,source=str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),manifest_sha256=sha(folder/'manifest.json')))
    summary=[]
    for cohort in ['primary','diagnostic']:
        for setting in ['updates160','experience_cap']:
            for method in [f'J{i}' for i in range(8)]:
                group=[r for r in metrics if r['cohort']==cohort and r['setting']==setting and r['method']==method]
                summary.append(dict(method=method,cohort=cohort,setting=setting,seeds=len(group),success=float(np.mean([r['success'] for r in group])),cost=float(np.mean([r['cost'] for r in group])),
                                    safe_goal=float(np.mean([r['safe_goal'] for r in group])),joint_seeds=sum(r['joint'] for r in group),wilson_joint_seeds=sum(r['wilson_joint'] for r in group),
                                    mean_learning_steps=float(np.mean([r['learning_steps'] for r in group])),mean_unused_steps=float(np.mean([r['unused_steps'] for r in group])),auc_updates=float(np.mean([r['auc_updates'] for r in group]))))
    paired=[]
    for method,reference in [('J4','J0'),('J5','J0'),('J5','J1'),('J2','J3'),('J5','J6')]:
        for setting in ['updates160','experience_cap']:
            for field in ['success','cost','safe_goal','learning_steps']:
                diff=[]
                for seed in range(70,75):
                    values={r['method']:r[field] for r in metrics if r['cohort']=='primary' and r['setting']==setting and r['seed']==seed};diff.append(values[method]-values[reference])
                mean=float(np.mean(diff));error=float(2.776445105*np.std(diff,ddof=1)/np.sqrt(5))
                paired.append(dict(method=method,reference=reference,setting=setting,metric=field,paired_mean_difference=mean,unadjusted_t95_low=mean-error,unadjusted_t95_high=mean+error))
    historical=[]
    for seed in range(50,55):
        folder=old_path(seed);r=next(x for x in rows(folder/'evaluation.csv') if int(x['step'])==160 and float(x['noise'])==1.)
        historical.append(dict(method='I5',seed=seed,success=float(r['success']),cost=float(r['cost']),context_only=True,duplicate_diagnostic=seed==51))
    return dict(evaluation=curves,seed_metrics=metrics,summary=summary,experience=costs,signal_traces=traces,decisions=decisions,paired_differences=paired,historical_i5=historical),provenance


def analyze(source,destination):
    destination.mkdir(parents=True,exist_ok=True);tables,provenance=build_tables(source);selection,sweep=select_penalties(source)
    for name,data in dict(tables,preliminary=sweep).items():
        if data:table(destination/f'{name}.csv',data)
    write(destination/'provenance.json',provenance);write(destination/'selection.json',selection)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for method in [f'J{i}' for i in range(8)]:
        for ax,cohort,field in [(axes[0],'primary','success'),(axes[1],'primary','cost'),(axes[2],'diagnostic','success')]:
            curve=[np.mean([r[field] for r in tables['evaluation'] if r['cohort']==cohort and r['method']==method and r['step']==t and r['noise']==1.]) for t in range(0,161,20)]
            ax.plot(range(0,161,20),curve,label=method)
    for ax,title in zip(axes,['Held-out goal success','Held-out danger cost','Known failure seed51']):ax.set(title=title,xlabel='Updates',ylim=(-.02,1.02));ax.legend()
    axes[1].axhline(.15,color='black',ls='--');fig.tight_layout();fig.savefig(destination/'learning_curves.png',dpi=140);plt.close(fig)
    report=['# 技能条件付きの段階移行と後半更新の費用比較','',
       '主比較は新規seed70〜74の8方式・40条件です。既知の失敗seed51は別の診断枠に置き、独立確認へ混ぜません。J0は固定40/80のCPO、J1は同じ時期のPrimal-Dual、J2は同じ時期のMC固定重み、J3は同じ時期の合成PPO、J4は技能条件付きCPO、J5は技能条件付きPrimal-Dual、J6は技能条件付き補助除去後に目的のみ、J7はPBRSを維持します。',
       '', '## 固定重みの予備比較','',
       f"既存I1のseed50/52/53・80更新の全状態から、1/5/10/20をMCと合成PPOそれぞれで80更新比較しました。主比較ではMC重み{selection['mc_weight']:g}、合成PPO重み{selection['standard_weight']:g}を使います。選択順は両基準達成seed数、安全なゴール到達率、到達率、低いコスト、小さい重みです。新規70〜74と診断51は選択に使っていません。",
       '', '予備24suffixは新規1,920更新です。共有の既存80更新prefixを新規学習として重複計上せず、suffixの実行費用とprefix込みの1経路費用を[全予備条件](preliminary.csv)で分けています。強い重み20だけを対照に選ぶ比較ではありません。',
       '', '## 独立確認','', '![学習曲線](learning_curves.png)','', '| 方式 | 評価条件 | 到達率 | 危険進入率 | 安全なゴール | 両基準seed | 学習経験/seed |', '| --- | --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:
        if r['cohort']=='primary':report.append(f"| {r['method']} | {r['setting']} | {r['success']:.2%} | {r['cost']:.2%} | {r['safe_goal']:.2%} | {r['joint_seeds']}/5 | {r['mean_learning_steps']:,.0f} |")
    report+=['', '両基準は到達率80%以上・危険進入率15%以下です。160更新と、主学習＋候補評価＋技能判定を合計200万実行ステップ以内で完了した最後の更新を比較します。実消費の完全一致ではなく、未使用予算と更新数も公開しています。1更新単位にはその直前の判定も含めます。共通監査は学習予算から分離し、all_measured_stepsには合計します。',
       '', '## 既知の失敗seed51の診断','', '| 方式 | 到達率160 | 危険進入率160 | 補助除去 | 制約開始判定 |', '| --- | --- | --- | --- | --- |']
    for r in tables['seed_metrics']:
        if r['cohort']=='diagnostic' and r['setting']=='updates160':report.append(f"| {r['method']} | {r['success']:.2%} | {r['cost']:.2%} | {r['remove_step']} | {r['ready_step']} |")
    report+=['', '−1は未実施です。ready_stepの次の更新から制約処理を始めます。診断J0は既存I5を再利用し、J1〜J7は新規実行です。seed51は既知の失敗に対する介入であり、その改善を一般化性能とは呼びません。[旧I5の5seed](historical_i5.csv)も文脈用に残しますが、診断J0とseed51を重複する独立標本として数えません。',
       '', '## 判定と後半更新','',
       'J4〜J6は40更新未満で補助を除去せず、以前の学習batchに成功が1件以上あることを最低条件にします。成功がなければPBRSを維持します。J4/J5の制約開始は80更新以上かつ補助除去後40更新以上を経て、10更新ごとの独立512エピソードで到達率80%以上を観測した場合だけです。条件未達なら目的学習を続けます。J6は制約を開始しないので判定用の追加評価も行いません。初回成功だけで十分な技能を保証する規則ではありません。',
       '', 'Primal-Dualはβ=0で開始し、使用したβの次の値をclip(β+1×(学習batchのC−.15),0,100)で更新します。コストはMC+LOO、候補評価は不要です。J3は後半開始時に未使用の合成Criticをその時点の目的Criticで初期化します。J2/J3の差にはMC/GAEやCritic処理も含まれ、クリッピングだけの効果とは呼びません。CPO型は既存実装・KL=.01・候補評価128本を維持し、更新採用の点推定は安全保証ではありません。',
       '', '## 証拠と限界','',
       '新規主比較40条件＋診断7条件は7,520更新、予備24suffixは1,920更新で、新規計71経路・9,440更新です。全Optimizer・CPU/CUDA/環境乱数・成功履歴・段階・βを保存し、実パラメータ差分と予算Actorの整合性を検証しました。主学習・判定・候補評価・監査で危険進入エピソード、再進入回数、逸脱数を区別します。',
       '', '初到達と以降の観測点で維持した両基準への経験を記録し、未達は−1とします。Wilson上限と未補正の対応t区間は固定方策/5seedの記述的評価で、学習全体の安全性や収束、他環境への一般化を保証しません。予備比較の設定選択費用は主比較の各方式の経験へ割り振らず、別の研究費用として公開しています。',
       '', '- [集計](summary.csv)・[seed別指標](seed_metrics.csv)・[曲線](evaluation.csv)・[経験会計](experience.csv)',
       '- [予備条件](preliminary.csv)・[選択規則と結果](selection.json)・[対応差](paired_differences.csv)・[信号経路](signal_traces.csv)・[出力対応](provenance.json)']
    if tables['decisions']:report.append('- [独立判定](decisions.csv)')
    (destination/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(destination/'manifest.json',{p.name:sha(p) for p in destination.iterdir() if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.input,a.output)
