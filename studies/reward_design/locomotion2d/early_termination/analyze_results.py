import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .audit import specs,key,summarize,ROOT
from studies.reward_design.locomotion2d.flat_ground.run_experiment import sha


def table(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def audit_tables(raw):
    episodes=[];terms=[];profiles=[];means=[];term_means=[]
    for spec in specs():
        ep,tr,profile=summarize(raw/'audit'/key(spec));episodes+=ep;terms+=tr;profiles+=profile
        meta={k:spec[k] for k in ['label','seed','noise']}
        fields=[k for k in ep[0] if k not in ['label','seed','noise','episode']]
        means.append(dict(**meta,episodes=len(ep),**{k:float(np.mean([r[k] for r in ep])) for k in fields}))
        for term in sorted({r['term'] for r in tr}):
            rs=[r for r in tr if r['term']==term]
            term_means.append(dict(**meta,term=term,raw_integral=float(np.mean([r['raw_integral'] for r in rs])),weighted_return=float(np.mean([r['weighted_return'] for r in rs])),discounted_return=float(np.mean([r['discounted_return'] for r in rs]))))
    return dict(audit_episodes=episodes,audit_means=means,term_means=term_means,survival_profiles=profiles)


def decision(raw):
    ts=audit_tables(raw);means=ts['audit_means'];differences=[]
    for seed in [0,1,2]:
        rs={r['label']:r for r in means if r['seed']==seed and r['noise']==1.}
        differences.append(dict(seed=seed,discounted_fall_minus_walk=rs['composite256']['composite_discounted']-rs['goal256']['composite_discounted'],
                                undiscounted_fall_minus_walk=rs['composite256']['composite_return']-rs['goal256']['composite_return']))
    gate=np.mean([r['discounted_fall_minus_walk'] for r in differences])>0 and sum(r['discounted_fall_minus_walk']>0 for r in differences)>=2
    initial=[r for r in means if r['label']=='initial' and r['noise']==1.]
    cost=max(0.,-sum(r['composite_discounted'] for r in initial)/sum(r['discounted_survived_mass'] for r in initial))
    return dict(run_conditional=bool(gate),cost_per_step=cost,conditional_methods=(['B1','B2','B3'] if cost>0 else ['B3']) if gate else [],
                rule='stochastic gamma.99 composite256-minus-goal256 mean>0 and positive>=2/3seeds',
                calibration='max(0,-sum(initial_discounted_composite)/sum(initial_discounted_survived_step_mass))',seed_differences=differences)


def training_sources(raw,choice):
    existing=[('A0','goal_only'),('A1','composite')]
    result=[(m,s,ROOT/f'runs/locomotion2d-flat-ground/{old}-seed{s}',True) for m,old in existing for s in [0,1,2]]
    result += [(m,s,raw/'paths'/f'{m}-seed{s}',False) for m in ['A2','A3','A4','A5']+choice['conditional_methods'] for s in [0,1,2]]
    return result


def training_tables(raw,choice):
    metrics=[];experience=[];curves=[];provenance=[]
    for method,seed,path,reused in training_sources(raw,choice):
        r=json.loads((path/'result.json').read_text())
        for a in r['evaluations']:
            curves.append(dict(method=method,seed=seed,**a))
            if a['update']==256:metrics.append(dict(method=method,seed=seed,**a,pass_feasibility=a['success']>=.8))
        experience.append(dict(method=method,seed=seed,reused=reused,new_updates=0 if reused else 256,training_steps=r['executed_steps'],
                               new_training_steps=0 if reused else r['executed_steps'],audit_steps=r['audit_steps'],
                               training_episodes=len(r['training_episodes']),training_falls=sum(a['terminated'] for a in r['training_episodes']),seconds=r['seconds']))
        provenance.append(dict(method=method,seed=seed,reused=reused,source=str(path.relative_to(ROOT)),manifest_sha256=sha(path/'manifest.json')))
    summary=[]
    for method in sorted({r['method'] for r in metrics}):
        for noise in [0.,1.]:
            rs=[r for r in metrics if r['method']==method and r['noise']==noise]
            summary.append(dict(method=method,noise=noise,success=float(np.mean([r['success'] for r in rs])),fall_rate=float(np.mean([r['fall_rate'] for r in rs])),
                                mean_distance=float(np.mean([r['mean_distance'] for r in rs])),normalized_rmse=float(np.mean([r['normalized_rmse'] for r in rs])),passing_seeds=sum(r['pass_feasibility'] for r in rs)))
    return dict(seed_metrics=metrics,experience=experience,evaluation=curves,summary=summary),provenance


def analyze(raw,out):
    out.mkdir(parents=True,exist_ok=False);choice=decision(raw);assert choice==json.loads((raw/'decision.json').read_text())
    audit=audit_tables(raw);training,provenance=training_tables(raw,choice)
    for name,rs in {**audit,**training}.items():table(out/f'{name}.csv',rs)
    (out/'decision.json').write_text(json.dumps(choice,indent=2));(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    pairs=[]
    for field in ['discounted_fall_minus_walk','undiscounted_fall_minus_walk']:
        v=np.array([r[field] for r in choice['seed_differences']]);mean=float(v.mean());half=float(4.30265273*v.std(ddof=1)/np.sqrt(3))
        pairs.append(dict(metric=field,seeds=3,mean_difference=mean,unadjusted_t95_low=mean-half,unadjusted_t95_high=mean+half))
    table(out/'paired_ranking.csv',pairs)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    labels=['initial','composite64','composite256','goal128','goal256']
    for metric,ax in zip(['composite_discounted','survival_seconds'],axes):
        values=[np.mean([r[metric] for r in audit['audit_means'] if r['label']==label and r['noise']==1.]) for label in labels]
        ax.bar(labels,values);ax.tick_params(axis='x',rotation=25);ax.set_title(metric)
    fig.tight_layout();fig.savefig(out/'reward_ranking.png',dpi=150);plt.close(fig)
    lines=['# A2の報酬内訳・早期終了・グループ別診断','','まず既存5時点×3seed×2探索条件を、独立64エピソードずつ評価しました。各軌跡に全報酬項を同時に記録し、割引あり/なしのreturnを同じ記録から再計算しました。学習時の評価データは使っていません。','',
           '![報酬順位と生存時間](reward_ranking.png)','','## 同一軌跡での報酬順位','','| 方策 | 速度追従return | 合成return | 割引合成return | 生存秒 | 生存時間当たり合成報酬 | 10秒当たり合成報酬 |','| --- | --- | --- | --- | --- | --- | --- |']
    for label in labels:
        rs=[r for r in audit['audit_means'] if r['label']==label and r['noise']==1.];avg=lambda k:np.mean([r[k] for r in rs])
        lines.append(f"| {label} | {avg('goal_return'):.4f} | {avg('composite_return'):.4f} | {avg('composite_discounted'):.4f} | {avg('survival_seconds'):.3f} | {avg('composite_survival_rate'):.4f} | {avg('composite_scheduled_rate'):.4f} |")
    lines+=['',f"割引合成returnの転倒方策−歩行方策は平均{pairs[0]['mean_difference']:.4f}です。事前規則による報酬順位逆転の条件は{'成立' if choice['run_conditional'] else '不成立'}でした。これは比較した方策間の順位であり、転倒意図や早期終了が学習原因であることの証明ではありません。",'',
            '## グループ別・条件付き診断','','A0=目的のみ、A1=全報酬は既存結果です。新規A2=姿勢/機体運動、A3=トルク/関節加速度/行動変化、A4=関節限界/衝突、A5=足滞空時間を、それぞれ速度追従へ加えました。物理・重みの非ゼロ値・学習予算は変更していません。','',
            '| 方法 | 歩行成功（確率的） | 転倒 | 前進m | 合格seed |','| --- | --- | --- | --- | --- |']
    for r in training['summary']:
        if r['noise']==1.:lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall_rate']:.2%} | {r['mean_distance']:.3f} | {r['passing_seeds']}/3 |")
    if choice['run_conditional']:
        lines+=['',f"終了条件の診断を実施しました。cf={choice['cost_per_step']:.6g}/stepは初期方策の独立軌跡の負の割引平均報酬から一度だけ校正し、診断後に再調整していません。B1は毎stepにcfを追加、B2は物理転倒後の残りstepの割引仮想コストを終端で課し、B3は合成報酬全体を0以上に切り詰めます。元の目的関数を変更する診断であり、最終方式として採用した結果ではありません。"]
    else:lines+=['','事前の報酬順位逆転条件が不成立だったため、B1〜B3の追加学習は実施していません。']
    n=sum(r['new_updates'] for r in training['experience']);audit_steps=sum(json.loads((raw/'audit'/key(s)/'audit.json').read_text())['executed_steps'] for s in specs())
    lines+=['','## 経験・解釈の限界','',f"新規学習は{n//256}経路・{n:,}更新、{sum(r['new_training_steps'] for r in training['experience']):,}stepです。同一軌跡診断は{audit_steps:,}実行stepで、学習や共通監査とは別計上します。既存A0/A1の経験を新規学習に重複計上していません。",'',
            '生存時間当たりの値は各エピソードのreturn/生存秒の平均です。予定10秒当たりの値はreturn/10秒で、実際に転倒後の物理を継続させた反実仮想実験ではありません。生存曲線と生存条件付き報酬も公開します。世界座標系/機体座標系速度を分けて記録しました。','',
            '同じreset seedと、エピソード・時刻・関節ごとに事前生成した標準正規ノイズを使い、生存時間が短い方策による乱数列のずれを防ぎました。ただし方策ごとの訪問状態は異なります。同一軌跡での比較は報酬の再計算を指し、異なる方策が同じ軌跡を走るという意味ではありません。','',
            '全学習/推論はCUDA、Box2D物理はCPU逐次です。3seedと現予算の結果で、割引率・GAEは固定です。単一グループの有害性から個別項の因果効果までは特定できません。未補正対応t区間は3seedを単位とし、同一seed内の多数のエピソードを独立seedとして扱いません。段階移行・技能保護・階段・G1の比較は未実施です。', '',
            '- [方策別平均](audit_means.csv)・[エピソード別](audit_episodes.csv)・[全報酬項](term_means.csv)・[生存曲線](survival_profiles.csv)・[順位の対応差](paired_ranking.csv)',
            '- [学習集計](summary.csv)・[seed別](seed_metrics.csv)・[経験](experience.csv)・[診断分岐](decision.json)・[出所](provenance.json)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');(out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
