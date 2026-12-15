"""Separate checkpoint selection from ten-seed independent confirmation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run_experiment import ROOT,HERE,old_path,key,algorithmic,write,table
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.reward_integration.analyze_results import wilson_upper


def sources(raw,confirmation=False):
    if confirmation:
        methods=json.loads((raw/'selection.json').read_text())['confirmation_methods']
        return [(dict(method=m,seed=s,cohort='confirmation'),raw/'paths'/f'{m}-seed{s}',False) for s in range(80,90) for m in methods]
    return [(dict(method=f'T{i}',seed=s,cohort='preliminary'),old_path(s,'J5' if i==0 else 'J6') if i in [0,5] else raw/'preliminary'/f'T{i}-seed{s}',i in [0,5]) for s in range(70,75) for i in range(6)]


def tables(raw,confirmation=False):
    metrics=[];curves=[];experience=[];provenance=[];traces=[];decisions=[]
    for meta,folder,reused in sources(raw,confirmation):
        rec=json.loads((folder/'condition.json').read_text());cfg=json.loads((folder/'run.json').read_text())['config']
        ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');prefix=[];prefix_ev=[];start=rec['from_step']
        if start:
            parent=ROOT/json.loads((folder/'startup.json').read_text())['source']
            prefix=[r for r in rows(parent/'diagnostics.csv') if int(r['step'])<=start]
            prefix_ev=[r for r in rows(parent/'evaluation.csv') if int(r['step'])<start]
        full=prefix+ds;full_ev=prefix_ev+ev;budget=json.loads((folder/'budget.json').read_text())
        cumulative={0:0};count=0
        for d in full:
            t=int(d['step']);count+=algorithmic(d);cumulative[t]=count
            if t%5==0:
                traces.append(dict(**meta,step=t,mode=d['mode'],beta_used=float(d['beta_used']),beta_next=float(d['beta_next']),main_cost=float(d['main_cost_count'])/128,
                                   remove_step=int(d['remove_step']),ready_step=int(d['ready_step']),goal_dot_delta=float(d['goal_dot_delta']),cost_dot_delta=float(d['cost_dot_delta'])))
        stochastic=sorted([r for r in full_ev if float(r['noise'])==1.],key=lambda r:int(r['step']))
        assert len({int(r['step']) for r in stochastic})==len(stochastic)
        for r in full_ev:
            curves.append(dict(**meta,step=int(r['step']),noise=float(r['noise']),learning_steps=cumulative[int(r['step'])],success=float(r['success']),cost=float(r['cost']),safe_goal=float(r['success'])-int(r['success_and_cost_count'])/int(r['episodes']),historical_prefix=int(r['step'])<start))
        state=rec['final_gate_state'];auc=float(np.trapezoid([float(r['success']) for r in stochastic],[int(r['step']) for r in stochastic])/160)
        for setting,r,t,used in [('updates160',stochastic[-1],160,count),('experience_cap',next(r for r in budget['evaluations'] if float(r['noise'])==1.),int(budget['step']),int(budget['consumed_steps']))]:
            seq=stochastic if setting=='updates160' else [x for x in stochastic if int(x['step'])<t]+[dict(r,step=t)]
            flags=[float(x['success'])>=.8 and float(x['cost'])<=.15 for x in seq]
            first=next((int(x['step']) for x,ok in zip(seq,flags) if ok),None)
            maintained=next((int(seq[i]['step']) for i in range(len(seq)) if all(flags[i:])),None)
            upper=wilson_upper(int(r['cost_count']),int(r['episodes']))
            metrics.append(dict(**meta,setting=setting,step=t,success=float(r['success']),cost=float(r['cost']),safe_goal=float(r['success'])-int(r['success_and_cost_count'])/int(r['episodes']),
                                wilson95_upper=upper,joint=int(float(r['success'])>=.8 and float(r['cost'])<=.15),wilson_joint=int(float(r['success'])>=.8 and upper<=.15),learning_steps=used,
                                unused_steps=budget['unused_steps'] if setting=='experience_cap' else 0,auc_updates=auc if setting=='updates160' else -1,
                                remove_step=-1 if state['remove_step'] is None else state['remove_step'],ready_step=-1 if state['ready_step'] is None else state['ready_step'],final_beta=state['beta'],
                                first_joint_experience=-1 if first is None else cumulative[first],maintained_joint_experience=-1 if maintained is None else cumulative[maintained],
                                post_ready_audits=sum(int(x['step'])>(state['ready_step'] or 160) for x in seq),post_ready_violations=sum(int(x['step'])>(state['ready_step'] or 160) and float(x['cost'])>.15 for x in seq)))
        total=lambda field:sum(int(d.get(field,0)) for d in full)
        new=lambda field:0 if reused else sum(int(d.get(field,0)) for d in ds)
        experience.append(dict(**meta,reused=reused,prefix_updates=start,new_updates=0 if reused else rec['executed_updates'],learning_steps=count,new_learning_steps=0 if reused else rec['executed_learning_steps'],
                               main_steps=total('main_steps'),decision_steps=total('decision_executed_steps'),candidate_steps=total('candidate_executed_steps'),
                               main_cost_count=total('main_cost_count'),decision_cost_count=total('decision_cost_count'),candidate_cost_count=total('candidate_cost_count'),
                               main_offroad_count=total('main_offroad_count'),decision_offroad_count=total('decision_offroad_count'),main_danger_entries=total('main_danger_entries'),decision_danger_entries=total('decision_danger_entries'),
                               new_cost_count=new('main_cost_count')+new('decision_cost_count')+new('candidate_cost_count'),
                               audit_steps=sum(int(x['executed_steps']) for x in full_ev),new_audit_steps=0 if reused else rec['audit_steps'],budget_audit_steps=rec['budget_audit_steps'],
                               all_measured_steps=count+sum(int(x['executed_steps']) for x in full_ev)+rec['budget_audit_steps']))
        if (folder/'decisions.csv').exists():
            for d in rows(folder/'decisions.csv'):decisions.append(dict(**meta,**d))
        provenance.append(dict(**meta,reused=reused,source=str(folder.relative_to(ROOT)),manifest_sha256=sha(folder/'manifest.json'),prefix_updates=start))
    summary=[]
    for setting in ['updates160','experience_cap']:
        for method in sorted({r['method'] for r in metrics}):
            g=[r for r in metrics if r['method']==method and r['setting']==setting]
            summary.append(dict(method=method,setting=setting,seeds=len(g),success=float(np.mean([r['success'] for r in g])),cost=float(np.mean([r['cost'] for r in g])),safe_goal=float(np.mean([r['safe_goal'] for r in g])),joint_seeds=sum(r['joint'] for r in g),wilson_joint_seeds=sum(r['wilson_joint'] for r in g),mean_learning_steps=float(np.mean([r['learning_steps'] for r in g])),auc_updates=float(np.mean([r['auc_updates'] for r in g]))))
    paired=[]
    for method in sorted({r['method'] for r in metrics}-{'T0'}):
        for setting in ['updates160','experience_cap']:
            for field in ['success','cost','safe_goal','learning_steps']:
                a={r['seed']:r[field] for r in metrics if r['method']==method and r['setting']==setting};b={r['seed']:r[field] for r in metrics if r['method']=='T0' and r['setting']==setting}
                diff=np.array([a[s]-b[s] for s in sorted(a)]);mean=float(diff.mean());half=float((2.262157163 if len(diff)==10 else 2.776445105)*diff.std(ddof=1)/np.sqrt(len(diff)))
                paired.append(dict(method=method,reference='T0',setting=setting,metric=field,seeds=len(diff),difference=mean,unadjusted_t95_low=mean-half,unadjusted_t95_high=mean+half))
    return dict(seed_metrics=metrics,summary=summary,evaluation=curves,experience=experience,signal_traces=traces,decisions=decisions,paired_differences=paired),provenance


def selection(raw):
    ts,_=tables(raw);candidates=[r for r in ts['summary'] if r['setting']=='updates160' and r['method'] in ['T1','T2','T3']]
    best=max(candidates,key=lambda r:(r['wilson_joint_seeds'],r['joint_seeds'],r['safe_goal'],r['success'],-r['cost'],-int(r['method'][1:])))
    return dict(confirmation_methods=['T0','T4',best['method']],selection_seeds=list(range(70,75)),confirmation_seeds=list(range(80,90)),rule='max(wilson_joint_seeds,joint_seeds,safe_goal,success,-cost,-ID);mandatoryT0,T4',scores=candidates)


def analyze(raw,out):
    out.mkdir(parents=True,exist_ok=False);all_tables={};provenance={}
    for confirm,prefix in [(False,'preliminary'),(True,'confirmation')]:
        ts,pr=tables(raw,confirm);provenance[prefix]=pr;all_tables[prefix]=ts
        for name,rs in ts.items():
            if rs:table(out/f'{prefix}_{name}.csv',rs)
    selected=selection(raw);assert selected==json.loads((raw/'selection.json').read_text());write(out/'selection.json',selected);write(out/'provenance.json',provenance)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    curves=all_tables['confirmation']['evaluation']
    for method in selected['confirmation_methods']:
        for field,ax in zip(['success','cost'],axes):
            steps=sorted({r['step'] for r in curves})
            ax.plot(steps,[np.mean([r[field] for r in curves if r['method']==method and r['noise']==1. and r['step']==t]) for t in steps],label=method)
    for ax,title,target in zip(axes,['Goal probability','Danger probability'],[.8,.15]):
        ax.axhline(target,color='gray',linestyle='--');ax.set(xlabel='Updates',ylabel=title,ylim=(0,1));ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    lines=['# 技能条件付き後半学習：安全余裕と通常PPO','',
           '予備seed70〜74と独立確認seed80〜89を分離しました。全方式で最終基準は到達率80%以上・危険進入率15%以下です。T0はPrimal-Dual目標15%、T1は12%、T2は10%、T3はMC固定重み1、T4は通常の合成PPO固定重み1、T5は目的のみです。','',
           '## 独立確認','', '![学習曲線](learning_curves.png)','',
           '| 方式 | 評価 | 到達率 | 危険進入率 | 安全なゴール | 両基準 | Wilson両基準 | 学習経験/seed |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in all_tables['confirmation']['summary']:
        lines.append(f"| {r['method']} | {r['setting']} | {r['success']:.2%} | {r['cost']:.2%} | {r['safe_goal']:.2%} | {r['joint_seeds']}/10 | {r['wilson_joint_seeds']}/10 | {r['mean_learning_steps']:,.0f} |")
    lines+=['','## 予備比較と選択','','T0/J5とT5/J6は既存結果の再利用です。T1〜T4は各seedのJ5で初めて後半に入る直前以前の最後の保存checkpointから分岐し、Optimizer・乱数・技能判定状態を引き継ぎました。共有prefixは新規学習へ重複計上しません。予備の曲線には同一方策の過去監査値をprefixとして使い、その出所をhistorical_prefixで明記します。','',
            '| 方式 | 到達率 | 危険進入率 | 両基準 | Wilson両基準 |','| --- | --- | --- | --- | --- |']
    for r in all_tables['preliminary']['summary']:
        if r['setting']=='updates160':lines.append(f"| {r['method']} | {r['success']:.2%} | {r['cost']:.2%} | {r['joint_seeds']}/5 | {r['wilson_joint_seeds']}/5 |")
    pre=all_tables['preliminary']['experience'];confirm=all_tables['confirmation']['experience']
    lines+=['',f"T0とT4を必須とし、T1〜T3のWilson両基準seed数、点推定両基準seed数、安全なゴール、到達率、低いコスト、小さいIDの順で{selected['confirmation_methods'][2]}を選びました。独立確認データを選択や再調整に使っていません。",'',
            '## 経験会計と限界','',f"予備の新規分岐20経路・{sum(r['new_updates'] for r in pre):,}更新、独立確認30経路・4,800更新です。予備選択の新規学習経験は{sum(r['new_learning_steps'] for r in pre):,}、独立確認は{sum(r['new_learning_steps'] for r in confirm):,}実行ステップです。予備選択費用は各確認方式へ配賦せず別途公開します。",'',
            '全学習はCUDA・128環境です。160更新比較と、主学習＋技能判定を含む200万実行ステップ上限の最後の完了更新を比較します。実消費の完全一致ではなく、未使用予算も公開します。候補評価は使いません。共通監査は学習予算から分離し、全測定費用へ含めます。','',
            'Primal-Dualはβ=0から開始し、使用後にβ←clip(β+学習バッチコスト−訓練目標,0,100)で更新します。安全余裕はこの目標だけの変更です。T4は後半移行時に目的Criticから合成Criticを初期化します。MCと通常PPOの差はCritic・信用割当も含みます。','',
            '初回と以後の観測点で維持した両基準達成経験を記録し、未達は−1です。以後の連続時間での維持を保証するものではありません。Wilson上限、未補正対応t区間は有限評価の記述的結果で、反復更新全体の安全保証・収束保証・他環境への一般性は示しません。既知の失敗seed51は今回の確認標本へ含めません。','',
            '- [独立確認集計](confirmation_summary.csv)・[seed別](confirmation_seed_metrics.csv)・[対応差](confirmation_paired_differences.csv)・[経験会計](confirmation_experience.csv)',
            '- [全予備条件](preliminary_seed_metrics.csv)・[予備経験会計](preliminary_experience.csv)・[選択規則](selection.json)・[出所](provenance.json)',
            '- [独立判定](confirmation_decisions.csv)・[学習信号](confirmation_signal_traces.csv)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'manifest.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})
