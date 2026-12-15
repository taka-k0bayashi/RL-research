import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .audit import specs,key,summarize
from .run_experiment import ROOT,sha


def table(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def training_sources(raw):
    rs=[('C0',s,ROOT/f'runs/locomotion2d-flat-ground/goal_only-seed{s}',True) for s in [0,1,2]]
    rs += [('C6',s,ROOT/f'runs/locomotion2d-early-termination/paths/A3-seed{s}',True) for s in [0,1,2]]
    return rs+[(f'{phase}{i}',s,raw/'paths'/f'{phase}{i}-seed{s}',False) for phase,ids in [('C',range(1,6)),('D',range(5))] for i in ids for s in [0,1,2]]


def build(raw):
    episodes=[];bins=[];metrics=[];curves=[];experience=[];provenance=[];audit_experience=[]
    for spec in specs():
        ep,bs=summarize(raw/'audit'/key(spec));episodes+=ep;bins+=bs
        meta=json.loads((raw/'audit'/key(spec)/'audit.json').read_text())
        audit_experience.append(dict(**spec,episodes=meta['episodes'],executed_steps=meta['executed_steps'],seconds=meta['seconds'],checkpoint=meta['checkpoint'],trace_sha256=meta['trace_sha256']))
        fields=[k for k in ep[0] if k not in ['method','seed','noise','episode']]
        metrics.append(dict(**spec,episodes=len(ep),**{k:float(np.mean([r[k] for r in ep])) for k in fields}))
    matched=[]
    for spec in specs():
        own=[r for r in bins if r['method']==spec['method'] and r['seed']==spec['seed'] and r['noise']==spec['noise'] and r['upright'] and r['bin'] in [4,5]]
        ref=[r for r in bins if r['method']=='C0' and r['seed']==spec['seed'] and r['noise']==spec['noise'] and r['upright'] and r['bin'] in [4,5]]
        own.sort(key=lambda r:r['bin']);ref.sort(key=lambda r:r['bin']);valid=all(r['steps']>=100 for r in own+ref)
        total=sum(r['steps'] for r in ref);w=[r['steps']/total if total else 0. for r in ref]
        matched.append(dict(**spec,valid=valid,bin_075_steps=own[0]['steps'],bin_100_steps=own[1]['steps'],reference_075_weight=w[0],reference_100_weight=w[1],
                            matched_torque_square=sum(a*b['mean_torque_square'] for a,b in zip(w,own)) if valid else '',
                            matched_mechanical_power=sum(a*b['mean_power'] for a,b in zip(w,own)) if valid else ''))
    losses=[]
    for r in metrics:
        if not r['method'].startswith('D') or r['noise']!=1.:continue
        ref=next(a for a in metrics if a['method']=='C0' and a['seed']==r['seed'] and a['noise']==1.)
        d0=next(a for a in metrics if a['method']=='D0' and a['seed']==r['seed'] and a['noise']==1.)
        eligible=ref['success']>=.8
        losses.append(dict(method=r['method'],seed=r['seed'],reference_success=ref['success'],final_success=r['success'],difference_from_reference=r['success']-ref['success'],
                           difference_from_D0=r['success']-d0['success'],eligible_reference=eligible,
                           acquired_skill_loss=eligible and (r['success']<=ref['success']-.2 or r['success']<.8)))
    for method,seed,path,reused in training_sources(raw):
        r=json.loads((path/'result.json').read_text());late=method.startswith('D')
        for e in r['evaluations']:curves.append(dict(method=method,seed=seed,**e))
        experience.append(dict(method=method,seed=seed,reused=reused,new_updates=0 if reused else r['config']['updates'],new_training_steps=0 if reused else r['executed_steps'],
                               shared_prefix_steps=524288 if late else 0,effective_training_steps=r['executed_steps']+(524288 if late else 0),audit_steps=r['audit_steps'],
                               new_audit_steps=0 if reused else r['audit_steps'],seconds=r['seconds'],training_episodes=len(r['training_episodes']),training_falls=sum(a['terminated'] for a in r['training_episodes'])))
        provenance.append(dict(method=method,seed=seed,reused=reused,source=str(path.relative_to(ROOT)),manifest_sha256=sha(path/'manifest.json')))
    summary=[]
    for method in ['C0','C1','C2','C3','C4','C5','C6','D0','D1','D2','D3','D4']:
        for noise in [0.,1.]:
            rs=[r for r in metrics if r['method']==method and r['noise']==noise]
            summary.append(dict(method=method,noise=noise,seeds=3,success=float(np.mean([r['success'] for r in rs])),fall_rate=float(np.mean([r['fall'] for r in rs])),
                                survival_seconds=float(np.mean([r['survival_seconds'] for r in rs])),distance=float(np.mean([r['distance'] for r in rs])),
                                body_rmse=float(np.mean([r['body_rmse'] for r in rs])),world_rmse=float(np.mean([r['world_rmse'] for r in rs])),
                                goal_fraction=float(np.mean([r['goal_fraction'] for r in rs])),motor_torque_square=float(np.mean([r['motor_torque_square'] for r in rs])),
                                mechanical_abs_work=float(np.mean([r['mechanical_abs_work'] for r in rs])),passing_seeds=sum(r['success']>=.8 for r in rs)))
    paired=[]
    for method in ['D1','D2','D3','D4']:
        for field in ['success','fall','goal_fraction','distance','motor_torque_square','mechanical_abs_work']:
            a={r['seed']:r[field] for r in metrics if r['method']==method and r['noise']==1.};b={r['seed']:r[field] for r in metrics if r['method']=='D0' and r['noise']==1.}
            diff=np.array([a[s]-b[s] for s in [0,1,2]]);mean=float(diff.mean());half=float(4.30265273*diff.std(ddof=1)/np.sqrt(3))
            paired.append(dict(method=method,reference='D0',metric=field,mean_difference=mean,unadjusted_t95_low=mean-half,unadjusted_t95_high=mean+half))
    return dict(episodes=episodes,speed_bins=bins,seed_metrics=metrics,matched_speed=matched,skill_losses=losses,evaluation=curves,experience=experience,audit_experience=audit_experience,summary=summary,paired_differences=paired),provenance


def reward_identity():
    old=ROOT/'studies/reward_design/locomotion2d/early_termination/results'
    with (old/'audit_means.csv').open(encoding='utf-8',newline='') as f:rs=list(csv.DictReader(f))
    choice=json.loads((old/'decision.json').read_text());cost=choice['cost_per_step'];gamma=.99;T=500;constant=cost*(1-gamma**T)/(1-gamma);errors=[]
    from studies.reward_design.locomotion2d.early_termination.learner import terminal_tail
    for length in range(1,T+1):
        b1=cost*sum(gamma**t for t in range(length));b2=-gamma**(length-1)*terminal_tail(cost,gamma,T-length);errors.append(abs(b1-b2-constant))
    fall=[r for r in rs if r['label']=='composite256' and float(r['noise'])==1.];walk=[r for r in rs if r['label']=='goal256' and float(r['noise'])==1.]
    gap=float(np.mean([float(r['composite_discounted']) for r in fall])-np.mean([float(r['composite_discounted']) for r in walk]))
    mass_gap=float(np.mean([float(r['discounted_survived_mass']) for r in walk])-np.mean([float(r['discounted_survived_mass']) for r in fall]))
    return dict(gamma=gamma,horizon=T,cost_per_step=cost,constant_return_difference=constant,max_identity_error=max(errors),critical_cost=gap/mass_gap,
                interpretation='Sampled policy rankings and return identity, not equivalence of PPO updates or optimality of these policies.')


def analyze(raw,out):
    out.mkdir(parents=True,exist_ok=False);ts,provenance=build(raw)
    for name,rs in ts.items():table(out/f'{name}.csv',rs)
    identity=reward_identity();(out/'reward_identity.json').write_text(json.dumps(identity,indent=2));(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for prefix,ax in zip(['C','D'],axes):
        methods=[r['method'] for r in ts['summary'] if r['method'].startswith(prefix) and r['noise']==1.]
        ax.bar(methods,[next(r['success'] for r in ts['summary'] if r['method']==m and r['noise']==1.) for m in methods]);ax.set(ylim=(0,1),ylabel='Walking success',title='Cold components' if prefix=='C' else 'Post-skill efficiency')
    fig.tight_layout();fig.savefig(out/'learning_outcomes.png',dpi=150);plt.close(fig)
    lines=['# A2の運動コスト分解と技能獲得後の効率化','','C群は速度追従に個別コストを加える冷開始、D群は目的のみ256更新の共通checkpointからの後半学習です。両群は異なる問い・異なる予算なのでまとめて同一条件比較とは扱いません。','',
           '![歩行成功](learning_outcomes.png)','','## C群：個別成分','','C0=既存目的のみ、C1=トルク、C2=関節加速度、C3=行動変化、C4=加速度＋行動変化、C5=全報酬からトルクだけ除去、C6=既存A3です。新規C1〜C5は各256更新/524,288step、元の非ゼロ重みを保持します。','',
           '| 方法 | 成功 | 転倒 | 生存秒 | 前進m | トルク二乗積分 | 絶対機械仕事 | 合格seed |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in ts['summary']:
        if r['method'].startswith('C') and r['noise']==1.:lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall_rate']:.2%} | {r['survival_seconds']:.3f} | {r['distance']:.3f} | {r['motor_torque_square']:.2f} | {r['mechanical_abs_work']:.2f} | {r['passing_seeds']}/3 |")
    lines+=['','## D群：技能獲得後の128更新','','D0=速度追従継続、D1=元のA3、D2=A3×0.1、D3=A3×0.3、D4=全報酬です。すべて速度追従に追加し、各128更新/262,144stepを新規実行しました。参照方策はC0と同じgoal_only256です。','',
            '| 方法 | 成功 | 転倒 | 生存秒 | 前進m | トルク二乗積分 | 絶対機械仕事 |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in ts['summary']:
        if r['method'].startswith('D') and r['noise']==1.:lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall_rate']:.2%} | {r['survival_seconds']:.3f} | {r['distance']:.3f} | {r['motor_torque_square']:.2f} | {r['mechanical_abs_work']:.2f} |")
    lines+=['','### 技能の喪失判定','', '参照の独立確率的監査で成功率80%以上のseedについて、最終成功率が参照より20ポイント以上低下、または80%未満なら喪失フラグを立てました。閾値は原因診断用で一般的な最適値ではありません。D0との差も併記し、追加学習やresetそのものの影響と区別します。','']
    for method in ['D0','D1','D2','D3','D4']:
        rs=[r for r in ts['skill_losses'] if r['method']==method];lines.append(f"- {method}：参照適格{sum(r['eligible_reference'] for r in rs)}/3seed、喪失フラグ{sum(r['acquired_skill_loss'] for r in rs)}/3seed。")
    lines+=['','D5は今回実装・実行していません。ここで確認した技能喪失の有無を踏まえて次に検討する条件です。','',
            '## 同速度域の効率と計測','','世界座標の前方速度で区分し、姿勢|pitch|≤0.5の0.75〜1、1〜1.25m/s区間を、参照C0の速度分布の重みで比較します。両区間で参照・対象それぞれ100制御step以上ある場合だけ算出し、未達は欠測です。低速化・転倒で該当経験がなくなったものを効率改善とは扱いません。これは観測された速度への条件付けで、速度を強制した因果介入ではありません。区間の終了時速度で分類しています。','',
            'モータートルク二乗積分は5msごとの保持トルクを積分します。絶対機械仕事は各substepの前後の関節速度から∫Σ|τ qdot|dtを台形近似します。受動関節減衰と電力・回生・電池消費は含めません。報酬が使う制御周期最後のトルク値の積分も別列で残し、両者を同一視しません。計測の追加で物理軌跡・報酬が変わらないことをテストしました。','',
            '全体積分は転倒までの実行分で、予定10秒の残りは0として扱います。生存時間を短縮して減ったコストと、同速度での効率改善を必ず区別します。機体/世界座標の速度RMSE、目的return、生存時間をseed別に公開します。','',
            '## 引き継ぎ・経験・限界','','D群は方策・Critic・全正規化統計・Adam・CPU/CUDA乱数を同じgoal_only256から読み込みます。初期16観測で引き継ぎ統計を更新せず、全D条件で新しい環境を同じseed+100規則でresetします。Box2D接触ソルバは復元しておらず、厳密な物理再開ではありません。新規学習と参照の状態分布が変わる点をD0継続対照とともに記録しています。','',
            f"新規30経路・5,760更新・{sum(r['new_training_steps'] for r in ts['experience']):,}学習stepです。Dの共通事前学習は3seedで合計1,572,864stepの過去結果です。Dの各経路の有効予算には524,288stepを含めますが、新規実行や共有prefixの実行費用として15回重複計上しません。C0/C6も既存参照です。新規学習中の共通監査は{sum(r['new_audit_steps'] for r in ts['experience']):,}step、独立詳細監査は72条件×64エピソード・{sum(r['executed_steps'] for r in ts['audit_experience']):,}stepで別計上です。",'',
            f"既存データのB1/B2 return差が固定定数になることも確認しました。γ=.99、T=500で差は{identity['constant_return_difference']:.6f}、長さ1〜500の最大数値誤差は{identity['max_identity_error']:.3g}です。保存済み2方策の臨界cfは{identity['critical_cost']:.6f}です。PPOの学習経路が等しいという意味ではありません。",'',
            '全学習・方策推論はCUDA、物理はCPU逐次16環境です。3seedの機構診断であり、未補正t区間・同速度条件付けから一般的な優位性・安全性・効率化の因果関係は保証しません。階段・G1・D5・ハイパーパラメータ探索は未実施です。','',
            '- [集計](summary.csv)・[seed別](seed_metrics.csv)・[同速度域](matched_speed.csv)・[速度分布](speed_bins.csv)・[技能喪失](skill_losses.csv)',
            '- [学習曲線](evaluation.csv)・[経験](experience.csv)・[詳細監査の経験](audit_experience.csv)・[対応差](paired_differences.csv)・[報酬変換](reward_identity.json)・[出所](provenance.json)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');(out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
