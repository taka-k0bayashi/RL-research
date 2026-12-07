"""Compact aggregate artifacts; retain raw checkpoints and vectors outside Git."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from studies.reward_design.risky_corridor.constrained_updates.verify_results import verify,rows
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write


def wilson_upper(failures,count):
    # Descriptive per-evaluation interval, not a sequential guarantee.
    p=failures/count;z=1.959963984540054
    return (p+z*z/(2*count)+z*np.sqrt(p*(1-p)/count+z*z/(4*count*count)))/(1+z*z/count)


def summarize(values,keys,metrics):
    groups={}
    for row in values:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    result=[]
    for identity,group in groups.items():
        r=dict(zip(keys,identity),seeds=len(group))
        for metric in metrics:
            v=np.array([float(x[metric]) for x in group]);r[metric]=float(v.mean());r[metric+'_std']=float(v.std(ddof=1)) if len(v)>1 else 0.
        result.append(r)
    return result


def make_gate(folder):
    records=json.loads((folder/'conditions.json').read_text());by={}
    for record in records:
        final=[r for r in rows(folder/record['evaluation_file']) if int(r['step'])==120 and float(r['noise'])==1.]
        assert len(final)==1
        by.setdefault(record['method'],[]).append(final[0])
    methods=[m for m in ['A4','A5'] if len(by[m])==5 and all(float(r['progress'])>=35 and float(r['failure'])<=.05 for r in by[m])]
    return dict(lower_constraints_authorized=bool(methods),qualifying_methods=methods,
        rule='A4_or_A5_all5_seeds_stochastic_heldout_progress_ge35_failure_le.05',
        evaluation_episodes=5000,statistical_safety_guarantee=False)


def analyze(raw,output):
    output.mkdir(parents=True,exist_ok=False)
    workflow=json.loads((raw/'scope.json').read_text())
    proofs={};evaluations=[];experience=[];diagnostics=[];seed_results=[]
    for stage in workflow['training_stages']:
        folder=raw/stage;proofs[stage]=verify(folder)
        cfg=json.loads((folder/'run.json').read_text())['config']
        for rec in json.loads((folder/'conditions.json').read_text()):
            ev=rows(folder/rec['evaluation_file'])
            for row in ev:evaluations.append(dict(constraint=cfg['constraint'],**row))
            for row in ev:
                if int(row['step'])!=120:continue
                seed_results.append(dict(constraint=cfg['constraint'],**row,
                    wilson_upper95=wilson_upper(int(row['failure_count']),int(row['episodes'])),
                    progress_pass=int(float(row['progress'])>=35),cost_pass=int(float(row['failure'])<=cfg['constraint']),
                    J20=float(row['progress'])/50-20*float(row['failure'])))
            experience.append(dict(stage=stage,constraint=cfg['constraint'],method=rec['method'],seed=rec['seed'],
                reused=rec['reused'],main_executed_steps=rec['main_executed_steps'],main_allocated_steps=rec['main_allocated_steps'],
                main_failures=rec['main_failures'],
                candidate_episodes=rec['candidate_episodes'],candidate_executed_steps=rec['candidate_executed_steps'],
                candidate_failures=rec['candidate_failures'],evaluation_episodes=sum(int(v['episodes']) for v in ev),
                evaluation_executed_steps=sum(int(v['executed_steps']) for v in ev)))
            if not rec['reused']:
                for row in rows(folder/f"diagnostics-{rec['method']}-seed{rec['seed']}.csv"):
                    diagnostics.append(dict(constraint=cfg['constraint'],**row))
    proofs['probes']=verify(raw/'probes');proofs['feasibility']=verify(raw/'feasibility')
    probes=rows(raw/'probes/probes.csv');courses=rows(raw/'probes/probe_courses.csv')
    final=summarize(seed_results,['constraint','method','noise'],['progress','failure','J20','cost_pass','progress_pass'])
    probe_summary=summarize(probes,['method','penalty','body_speed','noise'],['progress','failure','center_deviation'])
    paired=[]
    # Paired seed differences, with identical body speed, evaluation RNG and course
    # allocation. This is not matching the learned-policy state trajectories.
    for weight in [1.,5.,10.,20.]:
        for speed in [1.,2.,3.,4.5,6.]:
            for noise in [0.,1.]:
                diffs=[]
                for seed in range(5):
                    select=lambda m: next(r for r in probes if r['method']==m and float(r['penalty'])==weight and int(r['seed'])==seed and float(r['body_speed'])==speed and float(r['noise'])==noise)
                    q,p=select('Q'),select('P')
                    diffs.append([float(q[k])-float(p[k]) for k in ['failure','center_deviation','progress']])
                d=np.array(diffs);r=dict(penalty=weight,body_speed=speed,noise=noise)
                for j,k in enumerate(['failure','center_deviation','progress']):
                    r['Q_minus_P_'+k]=float(d[:,j].mean());r['seed_se_'+k]=float(d[:,j].std(ddof=1)/np.sqrt(5))
                paired.append(r)
    compact_diagnostics=summarize(diagnostics,['constraint','method','step'],
        ['weight','cost','goal_dot_delta','cost_dot_delta','raw_adam_goal_dot','accepted','recovery','critical_uncertain'])
    for name,values in [('seed_results',seed_results),('final_summary',final),('experience',experience),
        ('evaluation',evaluations),('training_diagnostics',compact_diagnostics),('probes',probes),
        ('probe_courses',courses),('probe_summary',probe_summary),('paired_skill',paired)]:table(output/f'{name}.csv',values)
    # Diagnostic table of actual Adam/preconditioned update direction vs raw score.
    directions=summarize(diagnostics,['constraint','method'],['goal_dot_delta','cost_dot_delta','raw_adam_goal_dot','weight','accepted','recovery'])
    table(output/'update_directions.csv',directions)
    violation=[]
    for stage in workflow['training_stages']:
        for rec in json.loads((raw/stage/'conditions.json').read_text()):
            if rec['reused']:continue
            ds=rows(raw/stage/f"diagnostics-{rec['method']}-seed{rec['seed']}.csv")
            excess=[max(0.,float(r['cost'])-rec['constraint']) for r in ds]
            violation.append(dict(stage=stage,method=rec['method'],seed=rec['seed'],
                sampled_cumulative_violation=sum(excess),sampled_max_cost=max(float(r['cost']) for r in ds)))
    table(output/'sampled_violations.csv',violation)
    write(output/'verification.json',proofs);write(output/'scope.json',workflow)
    write(output/'provenance.json',{stage:dict(run=json.loads((raw/stage/'run.json').read_text()),
        manifest_sha256=__import__('hashlib').sha256((raw/stage/'manifest.json').read_bytes()).hexdigest())
        for stage in workflow['training_stages']+['probes','feasibility']})
    for name in ['gate.json','checkpoint_inputs.json']:
        source=raw/'gate.json' if name=='gate.json' else raw/'probes/checkpoint_inputs.json'
        shutil.copy2(source,output/name)
    shutil.copy2(raw/'feasibility/feasibility.csv',output/'feasibility.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    for method in ['A0','A1','A2','A3','A4','A5']:
        selected=[r for r in final if float(r['noise'])==1 and r['method']==method]
        ax.scatter([r['failure']*100 for r in selected],[r['progress'] for r in selected],label=method)
    ax.set(xlabel='Observed failure (%)',ylabel='Progress',title='E1 stochastic execution; 5-seed means')
    ax.legend();fig.tight_layout();fig.savefig(output/'tradeoff.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method in ['R0','U','Q','P','M5']:
        chosen=[r for r in probe_summary if r['method']==method and float(r['noise'])==1 and (method in ['R0','M5'] or float(r['penalty'])==10.)]
        chosen.sort(key=lambda r:float(r['body_speed']))
        axes[0].plot([float(r['body_speed']) for r in chosen],[r['failure']*100 for r in chosen],marker='o',label=method)
        axes[1].plot([float(r['body_speed']) for r in chosen],[r['center_deviation'] for r in chosen],marker='o',label=method)
    axes[0].set(xlabel='Prescribed body speed',ylabel='Failure (%)');axes[1].set(xlabel='Prescribed body speed',ylabel='Active-step center deviation')
    axes[0].legend();fig.tight_layout();fig.savefig(output/'steering_skill.png',dpi=150);plt.close(fig)
    report=['# E1の自動重み・制約付き更新と固定速度技能評価','',
        '学習実行方策と、速度を外部固定した旋回技能を分けて評価しました。実験①は各方式120更新・5seedです。既存A0/A2は再学習せず同じ5,000件の評価条件で測り直しました。',
        '','## 制約付き更新','',
        '| 目標失敗率 | 手法 | 前進距離 | 逸脱率 | J20 | 制約達成seed |',
        '| --- | --- | --- | --- | --- | --- |']
    for r in final:
        if float(r['noise'])!=1:continue
        report.append(f"| {float(r['constraint']):.0%} | {r['method']} | {r['progress']:.3f} ± {r['progress_std']:.3f} | {r['failure']:.2%} | {r['J20']:.4f} | {round(5*r['cost_pass'])}/5 |")
    report+=['','環境外乱は常に有効、Actorは確率的です。各seed5,000エピソードの点推定を使い、seed間標準偏差と二項Wilson上限を別に保存しています。制約達成は統計的・逐次的な安全保証ではありません。',
        '', '![前進と失敗率](tradeoff.png)','', '### 追加閾値への移行', '',
        json.dumps(workflow['lower_decision'],ensure_ascii=False), '',
        '5%でA4またはA5の全5seedが前進35以上かつ逸脱率5%以下を満たす場合だけ、3%・2%へ進みます。各追加閾値では設計制御器の実現可能性を先に確認します。これは事前に固定した点推定による実行規則です。',
        '', '### 実更新と経験費用', '',
        'A1は全勾配と独立した2つの軌跡部分集合の臨界重み推定が整合する場合だけ上限を使います。不確かな場合は重み0、上限低下は即時反映し、上昇は平滑化します。これも固定20の希望重みと設計定数を持ち、完全な無調整方式ではありません。',
        'A3は前回までの双対値を用い、λ←clip(λ+C−δ,0,100)で更新します。初期λ=0です。',
        'A4は経験的KLのHessian-vector積とCGを用いたCPO型更新です。目標は目的GAE、コストは軌跡MC＋LOO、計量は最大1,024状態とdamping=.001から推定します。原論文の完全再実装・安全保証とは区別します。',
        'A5はAdamが生成したPPO候補全体を、MC目的・失敗勾配の2半空間へ単位計量で射影します。線形条件が両立しなければ回復へ移り、実KLと独立候補評価で採用を判定します。採用時は候補Adamのmomentを保持し、不採用時にはActorとmomentを戻します。Criticは学習を継続します。',
        'A4/A5の候補判定は更新ごとに独立した共通乱数の1,000件評価を使い、最大2候補を試します。この追加経験数・失敗数はexperience.csvに分離し、等経験数の優位性を主張しません。候補前が制約違反なら観測失敗率の低下、候補前が制約内なら観測失敗率≤δを要求します。有限標本で真の危険性を見逃す可能性があります。',
        '生勾配の内積、実際のAdam候補・採用差分、線形予測、経験的KL、回復・棄却を記録しました。期待目的の保証はありません。',
        '','## 固定車体速度での技能','',
        'R0・M5およびU/Q/Pの全4重み×5seedの70方策を、速度1/2/3/4.5/6、Actor決定論的/確率的、各1,000エピソードで評価しました。加速度を0とし初期速度を指定する介入で、各ステップの車体速度一致を確認しています。前進速度・訪問状態・生存時間まで一致するわけではありません。',
        '中心偏差は終了後を含めず全有効ステップで平均します。コース別・seed別・決定論的結果を保存し、Q−P差は同じseed・乱数条件で集計しました。主図の重み10は事前指定であり、全4重みの表を併記します。',
        '', '![速度別の旋回技能](steering_skill.png)','',
        '| 手法（U/Q/Pは重み10） | 速度4.5の逸脱率 | 速度6の逸脱率 |', '| --- | --- | --- |']
    for method in ['R0','U','Q','P','M5']:
        selected=lambda speed:next(r for r in probe_summary if r['method']==method and float(r['noise'])==1 and float(r['body_speed'])==speed and (method in ['R0','M5'] or float(r['penalty'])==10.))
        report.append(f"| {method} | {selected(4.5)['failure']:.2%} | {selected(6.)['failure']:.2%} |")
    report+=['','この介入でQの逸脱率が低ければ、通常実行時の減速だけでは説明できない技能差と整合します。ただし学習時の経験分布・操作分散・方策差を含む評価で、条件付き補正だけの因果効果や一律の優位性を保証しません。',
        '', '## データと再現','',
        '- [seed別の最終評価](seed_results.csv)・[学習評価](evaluation.csv)・[最終集計](final_summary.csv)',
        '- [経験費用](experience.csv)・[実更新](update_directions.csv)・[学習診断](training_diagnostics.csv)',
        '- [速度固定の集計](probe_summary.csv)・[コース別](probe_courses.csv)・[QとPの対応差](paired_skill.csv)',
        '- [検証](verification.json)・[実施範囲](scope.json)・[方策hash](checkpoint_inputs.json)',
        '', '重いチェックポイントと勾配配列はruns/に保持し、この報告には小さい集計を掲載します。各生出力のrun.jsonとmanifest.jsonで入力・出力hashと実CUDAを確認します。',
        '', '比較対象の出典：[Constrained Policy Optimization, Achiam et al., 2017](https://proceedings.mlr.press/v70/achiam17a.html)。本実験の局所近似・点推定による採否と原論文の保証を混同しません。']
    (output/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(output/'manifest.json',{p.name:__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    analyze(a.input,a.output)
