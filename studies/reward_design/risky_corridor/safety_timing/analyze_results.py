"""Compact analysis of shared timing, budget and switching paths."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.safety_timing import protocol as p
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.constrained_updates.analyze_results import summarize,wilson_upper
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write


def analyze(raw,output):
    output.mkdir(parents=True,exist_ok=False)
    cohorts=json.loads((raw/'cohorts.json').read_text());paths=json.loads((raw/'paths.json').read_text());scope=json.loads((raw/'scope.json').read_text())
    sources=json.loads((raw/'prefixes/prefix_inputs.json').read_text());prefix_source={(r['seed'],r['step']):r for r in sources}
    audit=rows(raw/'prefixes/audits.csv');decision=rows(raw/'prefixes/decisions.csv');switches=json.loads((raw/'switches.json').read_text())
    finals=[];curves=[];costs=[];diagnostics=[];times=[]
    for name,descs in cohorts.items():
        for desc in descs:
            data=p.read_path(desc);rec=data['record'];seed=desc['seed'];pre=desc['pretraining'];ds=data['diagnostics']
            identity=dict(cohort=name,seed=seed,pretraining=pre,budget=desc['budget'],kl=desc['kl'],dynamics=desc['dynamics'],kind=desc['kind'])
            controller_data=rows(p.ROOT/desc['folder']/f'controller-seed{seed}.csv') if desc['kind']=='curriculum' else []
            def control_at(t):
                if name in ['D1','D2','D3']:
                    kinds=['actual'] if name=='D1' else ['skill'] if name=='D2' else ['actual','skill']
                    used=[r for r in decision if int(r['seed'])==seed and int(r['step'])<=min(pre,t) and r['kind'] in kinds]
                else:used=[r for r in controller_data if int(r['step'])<=t]
                return sum(int(v['executed_steps']) for v in used),sum(int(v['failure_count']) for v in used)
            evaluations=[dict(v,total_updates=pre+int(v['post_step']) if desc['kind']=='suffix' else int(v['post_step'])) for v in data['evaluation']]
            if desc['kind']=='suffix':
                evaluations += [dict(v,total_updates=int(v['step']),post_step=-1) for v in audit if int(v['seed'])==seed and int(v['step'])<pre]
            for v in evaluations:
                curves.append(dict(**identity,total_updates=int(v['total_updates']),noise=float(v['noise']),progress=float(v['progress']),failure=float(v['failure'])))
            for noise in [0.,1.]:
                last=p.final(desc,noise);control_steps,control_fail=control_at(120)
                learning=data['prefix_steps']+rec['main_executed_steps']+rec['candidate_executed_steps']+control_steps
                failures=data['prefix_failures']+rec['main_failures']+rec['candidate_failures']+control_fail
                finals.append(dict(**identity,noise=noise,progress=float(last['progress']),failure=float(last['failure']),
                    failure_count=int(last['failure_count']),episodes=int(last['episodes']),joint_pass=int(p.joint(last)),
                    wilson_upper95=wilson_upper(int(last['failure_count']),int(last['episodes'])),
                    wilson_pass=int(wilson_upper(int(last['failure_count']),int(last['episodes']))<=.05),
                    learning_steps=learning,learning_failures=failures))
            costs.append(dict(**identity,shared_prefix_steps=data['prefix_steps'],shared_prefix_failures=data['prefix_failures'],
                main_steps=rec['main_executed_steps'],main_failures=rec['main_failures'],candidate_steps=rec['candidate_executed_steps'],
                candidate_episodes=rec['candidate_episodes'],candidate_failures=rec['candidate_failures'],
                controller_steps=control_steps,controller_failures=control_fail,
                audit_steps=sum(int(v['executed_steps']) for v in evaluations),audit_failures=sum(int(v['failure_count']) for v in evaluations),
                path_learning_steps=learning,path_learning_failures=failures))
            for v in ds:
                diagnostics.append(dict(**identity,post_step=int(v['post_step']),cost=float(v['cost']),accepted=float(v['accepted']),
                    recovery=float(v['recovery']),goal_dot_delta=float(v['goal_dot_delta']),cost_dot_delta=float(v['cost_dot_delta']),
                    accepted_kl=float(v['accepted_kl']),training_constraint=float(v.get('training_constraint',.05))))
            observed=sorted([v for v in evaluations if float(v['noise'])==1.],key=lambda r:int(r['total_updates']))
            first=next((v for v in observed if p.joint(v)),None)
            maintained=next((v for i,v in enumerate(observed) if all(p.joint(x) for x in observed[i:])),None)
            row=dict(**identity,first_observed_joint_update=int(first['total_updates']) if first else '',maintained_observed_joint_update=int(maintained['total_updates']) if maintained else '')
            for label,event in [('first',first),('maintained',maintained)]:
                step=int(event['total_updates']) if event else None
                if step is None:
                    row[label+'_learning_steps']='';row[label+'_sampled_failures']='';continue
                initial=prefix_source[seed,min(step,pre)] if desc['kind']=='suffix' else dict(executed_steps=0,failures=0)
                selected=[v for v in ds if int(v['total_updates'])<=step]
                csteps,cfails=control_at(step)
                row[label+'_learning_steps']=initial['executed_steps']+sum(int(float(v['main_steps']))+int(float(v['candidate_executed_steps'])) for v in selected)+csteps
                row[label+'_sampled_failures']=initial['failures']+sum(int(float(v['main_failures']))+int(float(v['candidate_failures'])) for v in selected)+cfails
            times.append(row)
    summary=summarize(finals,['cohort','noise'],['progress','failure','joint_pass','wilson_pass','learning_steps','learning_failures','pretraining'])
    curve=summarize(curves,['cohort','noise','total_updates'],['progress','failure'])
    diag=summarize(diagnostics,['cohort','post_step'],['cost','accepted','recovery','goal_dot_delta','cost_dot_delta','accepted_kl','training_constraint'])
    for name,values in [('seed_results',finals),('summary',summary),('experience',costs),('evaluation',curve),('training_diagnostics',diag),('time_to_joint_pass',times),('switches',switches)]:table(output/f'{name}.csv',values)
    # Sparse independent post-update audits measure disagreement, not every
    # unsafe accepted update or a true-probability safety violation.
    disagreements=[]
    for name in ['L0','L1','L2','L3']:
        for desc in cohorts[name]:
            path=p.read_path(desc)
            for row in path['evaluation']:
                step=int(row['post_step'])
                if step==0 or float(row['noise'])!=1.:continue
                stat=next(v for v in path['diagnostics'] if int(v['post_step'])==step)
                disagreements.append(dict(cohort=name,seed=desc['seed'],post_step=step,accepted=int(float(stat['accepted'])),
                    candidate_cost=float(stat['candidate_cost_after']),audit_failure=float(row['failure']),
                    point_disagreement=int(float(stat['accepted']) and float(stat['candidate_cost_after'])<=.05 and int(row['failure_count'])>.05*int(row['episodes']))))
    table(output/'candidate_audit_disagreement.csv',disagreements)
    write(output/'scope.json',scope);write(output/'cohorts.json',cohorts);write(output/'paths.json',paths)
    write(output/'prefix_inputs.json',sources)
    fresh=[p.read_path(d)['record'] for d in paths.values() if not d['history']]
    unique_cost=dict(new_unique_paths=len(fresh),new_optimized_paths=sum(r['post_updates']>0 for r in fresh),
        reused_suffix_paths=sum(d['history'] for d in paths.values()),
        main_steps=sum(r['main_executed_steps'] for r in fresh),candidate_steps=sum(r['candidate_executed_steps'] for r in fresh),
        main_failures=sum(r['main_failures'] for r in fresh),candidate_failures=sum(r['candidate_failures'] for r in fresh),
        audit_steps=sum(r['audit_executed_steps'] for r in fresh)+sum(int(r['executed_steps']) for r in audit),
        controller_steps=sum(r['controller_executed_steps'] for r in fresh)+sum(int(r['executed_steps']) for r in decision),
        feasibility_steps=sum(int(r['executed_steps']) for r in rows(raw/'bicycle_feasibility/feasibility.csv')),
        pretraining_reexecuted_steps=0,qualification_trials_excluded=True)
    write(output/'unique_execution_cost.json',unique_cost)
    write(output/'provenance.json',{key:dict(folder=d['folder'],history=d['history'],manifest_sha256=sha(p.ROOT/d['folder']/'manifest.json')) for key,d in paths.items()})
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ['S0','S1','S2','S3','S4','S5']:
        r=next(v for v in summary if v['cohort']==name and float(v['noise'])==1.)
        axes[0].scatter(r['pretraining'],r['progress'],label=name);axes[1].scatter(r['pretraining'],r['failure']*100,label=name)
    axes[0].set(xlabel='R0 pretraining updates',ylabel='Progress');axes[1].set(xlabel='R0 pretraining updates',ylabel='Failure (%)')
    axes[1].axhline(5,ls='--',color='black');axes[0].legend();fig.tight_layout();fig.savefig(output/'timing.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for name in ['L0','L1','L2','L3','D0','D1','D2','D3','D4']:
        chosen=[v for v in summary if v['cohort']==name and float(v['noise'])==1.]
        if chosen:ax.scatter(chosen[0]['learning_steps']/1e6,chosen[0]['progress'],label=name)
    ax.set(xlabel='Learning + candidate + required controller steps (millions/path)',ylabel='Progress');ax.legend(ncol=3)
    fig.tight_layout();fig.savefig(output/'cost.png',dpi=150);plt.close(fig)
    report=['# 安全制約の適用時期・候補評価費用・切り替え判定','',
        'E1のKL=.01で事前学習長と候補評価予算を切り分け、独立した介入技能評価による切り替えを比較しました。固定長・予算・切り替え経路が一致する場合は同じ結果を共有し、独立した新規学習に数えていません。',
        '', '## 最終評価','', '| 条件 | 前進距離 | 逸脱率 | 両基準達成 | Wilson上限も≤5% | 学習経験/経路 |', '| --- | --- | --- | --- | --- | --- |']
    for r in summary:
        if float(r['noise'])!=1.:continue
        report.append(f"| {r['cohort']} | {r['progress']:.3f} ± {r['progress_std']:.3f} | {r['failure']:.2%} | {round(5*r['joint_pass'])}/5 | {round(5*r['wilson_pass'])}/5 | {r['learning_steps']/1e6:.3f}百万 |")
    report+=['', '全て確率的Actor・5seed平均、各seed5,000件です。両基準は前進≥35かつ観測失敗率≤5%。Wilsonは各評価の二項95%上限であり、複数条件や逐次更新の全体安全保証ではありません。決定論的結果・seed別値を別表に保存しました。',
        '', '## 未学習CPOと事前学習長','',
        'S0〜S5はR0を0/20/40/60/80/100更新学習後にCPOへ切り替え、合計120更新です。全てKL=.01。S3は既存T2のKL=.01を共有します。cold_kl_matchはS0と同じ初期モデル・乱数・候補評価条件でKLだけを.001にした新規対照です。過去の冷開始A4とは乱数設定が異なるため、この一致対照を追加しました。',
        '', '![事前学習長](timing.png)','',
        'time_to_joint_pass.csvは20更新間隔の独立評価で初めて両基準を満たした時点と、その後の観測点でも維持した最初の時点を示します。途中の未評価更新については主張しません。経験数はそこまでの主学習・候補評価・切り替えに必要な評価、失敗数も同じ範囲です。研究用の独立監査は別費用として掲載します。',
        '', '## 候補評価の費用','',
        'L0/L1/L2/L3は共通の60＋60更新、候補1件あたり0/128/256/1,000エピソードです。0はsurrogateだけで採否を決めます。L3はS3と同じ経路です。候補前の評価も同じ予算を使い、その費用を計上しています。',
        'candidate_audit_disagreement.csvは20更新間隔で、採用時点推定と独立5,000件評価が5%境界で食い違った例を示します。真の失敗率は未知であり、全ての危険な更新を検出できる診断ではありません。訓練失敗、候補評価中の失敗、監査中の失敗を混同しません。',
        '', '![経験費用](cost.png)','',
        '予算選択は全5seedの両基準とL3平均前進の95%以上を満たす最小予算です。該当なしの場合は1,000を参照として維持し、経験効率改善を確認したとは呼びません。',
        '', '## 自動切り替えと連続制約化','',
        'D0は固定60、D1は通常前進≥50、D2は固定車体速度4.5で観測失敗率≤5%、D3は両方です。保存済みR0系列を20更新ごとに、各判定512件で評価しました。10更新時点のcheckpointがないため20間隔とし、検出遅れを許容する設計です。最初の成立時点で切り替え、その後の条件悪化で戻しません。120まで成立しない場合はR0を終了まで使用します。',
        '監視評価は学習系列と独立し、その乱数を消費しません。選択された保存prefixからの最適化経路がS/Lと同じなら再利用します。これは独立な再実験ではなく、同じ学習系列上の規則比較です。D0は判定評価を必要とせず、D1/D2/D3に必要な評価費用だけを各経路に加算します。',
        'D4はD2またはD3が全5seedで両基準を達成し、平均前進がD0の95%以上の場合だけ実施します。技能改善度kを固定速度4.5の失敗率から求め、許容率.9から.05へ補間します。初期技能コスト≤.05ならk=1です。技能推定の揺れにより制約が再び緩くなる可能性があり、単調な強化・収束・安全性は保証しません。',
        '', '実施判定：'+json.dumps(scope['curriculum_gate'],ensure_ascii=False),
        '', '## 固定した方式の別動力学条件での再学習','',
        'Sから全5seedで両基準を満たす条件のうち平均前進最大を選び、Lで選んだ予算と組み合わせてlocked_E1として確認しました。選択は同じE1の5seedを使う事後選択であり、最良値を独立確認した結果ではありません。選択が成立しない場合のfallbackもscope.jsonに記録します。',
        '別条件は自転車運動学モデルω=v/L·tan(操舵角)、L=2、最大操舵角=.6です。R0(B0)、P10(B1)、冷開始CPO(B2)、固定した二段階学習(B3)を各5seed、120更新で比較する設計です。'+('実現可能性を満たし、全20経路を実施しました。' if scope['bicycle_feasible'] else '設計制御器の実現可能性を満たさず、この20経路は実施していません。')+'コース・観測・報酬・外乱σ=.8は共通です。設計制御器による前進35以上・観測失敗5%以下の実現可能性が実行条件です。',
        'これは別の解析的動力学条件での再学習であり、未知環境へのzero-shot性能や独立した外部ベンチマークでの汎化を示す実験ではありません。自転車モデルの結果でE1側の方式を再選択しません。',
        '', '別動力学の実施可否：'+str(scope['bicycle_feasible']),
        '', '## データと限界','',
        'experience.csvは経路ごとの費用です。共有prefixと同じsuffixを重複して新規実行の総費用に加算してはいけません。paths.jsonが一意の実体、cohorts.jsonが比較名との対応です。学習費用と全研究費用（監査を含む）は異なります。入力・出力hashと実CUDA、モデル更新差分、会計を検証しました。',
        '- [最終集計](summary.csv)・[seed別評価](seed_results.csv)・[経験費用](experience.csv)',
        '- [到達時間](time_to_joint_pass.csv)・[切り替え](switches.csv)・[候補評価の食い違い](candidate_audit_disagreement.csv)',
        '- [学習診断](training_diagnostics.csv)・[実施範囲](scope.json)・[経路共有](cohorts.json)・[入力記録](provenance.json)',
        '', '補助報酬の自動消滅、実機の制約緩和、無条件の安全保証は今回の対象ではありません。']
    (output/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(output/'manifest.json',{f.name:sha(f) for f in output.iterdir() if f.is_file() and f.name!='manifest.json'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();analyze(args.input,args.output)
