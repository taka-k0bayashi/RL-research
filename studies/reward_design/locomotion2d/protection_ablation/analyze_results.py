import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.performance_protection.audit import summarize
from studies.reward_design.locomotion2d.performance_protection.analyze_results import wilson
from .run_experiment import ROOT,HERE,sha,rules
from .audit_plan import unique_pools

T95={1:12.7062047364,2:4.3026527297,3:3.1824463053,4:2.7764451052,5:2.5705818356,
     6:2.4469118488,7:2.364624251,8:2.306004135,9:2.262157163}


def table(file,rows):
    with Path(file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['status']);w.writeheader();w.writerows(rows)


def build(raw):
    selected=json.loads((raw/'source_selection.json').read_text());plan=json.loads((raw/'audit_map.json').read_text())
    eligible={q['seed']:q for q in selected if q['eligible']};pools=unique_pools(plan);cache={}
    episodes=[];bins=[];metrics=[];audit_experience=[];acquisition=[];qualifications=[];source_costs=[]
    for pool,entry in pools.items():
        folder=raw/'audit'/pool;cache[pool]=summarize(folder);meta=json.loads((folder/'audit.json').read_text())
        audit_experience.append(dict(pool=pool,checkpoint=entry['checkpoint'],episodes=meta['episodes'],executed_steps=meta['executed_steps'],seconds=meta['seconds']))
    for entry in plan:
        ep,bs=cache[entry['pool']];context=dict(endpoint=entry['endpoint'],pool=entry['pool'],checkpoint_update=entry['update'])
        ep=[dict(**r,**context) for r in ep];bs=[dict(**r,**context) for r in bs];episodes+=ep;bins+=bs
        fields=[k for k in ep[0] if k not in ['method','seed','noise','episode','endpoint','pool','checkpoint_update']]
        r={k:entry[k] for k in ['method','seed','noise','endpoint','pool','update']}
        r.update(episodes=len(ep),**{k:float(np.mean([a[k] for a in ep])) for k in fields})
        r['dense_floor']=eligible[entry['seed']]['dense_floor']
        r['success_wilson_low']=wilson(sum(a['success'] for a in ep),len(ep))[0]
        r['fall_wilson_high']=wilson(sum(a['fall'] for a in ep),len(ep))[1]
        r['point_pass']=r['success']>=.95 and r['fall']<=.05 and r['goal_fraction']>=r['dense_floor']
        r['wilson_pass']=r['success_wilson_low']>=.95 and r['fall_wilson_high']<=.05 and r['goal_fraction']>=r['dense_floor']
        metrics.append(r)
    matched=[]
    for entry in plan:
        pick=lambda method,endpoint:sorted([r for r in bins if r['method']==method and r['endpoint']==endpoint and r['seed']==entry['seed'] and r['upright'] and r['bin'] in [4,5]],key=lambda r:r['bin'])
        own,ref=pick(entry['method'],entry['endpoint']),pick('R','reference');valid=all(r['steps']>=100 for r in own+ref)
        total=sum(r['steps'] for r in ref);weights=[r['steps']/total if total else 0. for r in ref]
        matched.append(dict(method=entry['method'],seed=entry['seed'],endpoint=entry['endpoint'],valid=valid,
                            bin_075_steps=own[0]['steps'],bin_100_steps=own[1]['steps'],reference_075_weight=weights[0],reference_100_weight=weights[1],
                            matched_torque_square=sum(w*r['mean_torque_square'] for w,r in zip(weights,own)) if valid else '',
                            matched_mechanical_power=sum(w*r['mean_power'] for w,r in zip(weights,own)) if valid else ''))
    experience=[];ledger=[];decisions=[];monitors=[];resets=[];provenance=[]
    for q in selected:
        train_steps=monitor_steps=qual_steps=0
        for attempt in q['attempts']:
            aq=json.loads((ROOT/attempt['qualification']).read_text());rr=json.loads((ROOT/attempt['training']/'result.json').read_text())
            qual_steps+=aq['evaluation']['executed_steps'];train_steps+=rr['executed_steps'];monitor_steps+=rr['monitor_steps']
            qualifications.append(dict(seed=q['seed'],source_updates=aq['source_updates'],eligible=aq['eligible'],dense_floor=aq['dense_floor'],**aq['evaluation']))
            source_costs.append(dict(seed=q['seed'],source_updates=aq['source_updates'],training=attempt['training'],
                                     training_steps=rr['executed_steps'],monitor_steps=rr['monitor_steps'],qualification_steps=aq['evaluation']['executed_steps'],seconds=rr['seconds']+aq['seconds']))
        acquisition.append(dict(seed=q['seed'],eligible=q['eligible'],attempts=len(q['attempts']),source_updates=q['source_updates'],
                                checkpoint=q['checkpoint'],training_steps=train_steps,monitor_steps=monitor_steps,qualification_steps=qual_steps))
        if not q['eligible']:continue
        for method in rules()['methods']:
            folder=raw/'paths'/f"{method}-seed{q['seed']}";rr=json.loads((folder/'result.json').read_text());point=rr['budget_endpoint']
            context=dict(method=method,seed=q['seed'])
            for row in rr['ledger']:ledger.append(dict(**context,**row))
            for row in rr['monitors']:monitors.append(dict(**context,**row))
            for row in rr['resets']:resets.append(dict(**context,**row))
            for row in rr['decisions']:
                decisions.append(dict(**context,update=row['update'],accepted=row['accepted'],feasible=row['feasible'],efficiency_weight=row['efficiency_weight'],dense_floor=row['dense_floor'],**row['candidate']))
            experience.append(dict(**context,training_steps=rr['executed_steps'],monitor_steps=rr['monitor_steps'],selection_steps=rr['selection_steps'],
                                   total_suffix_steps=rr['total_suffix_steps'],historical_prefix_steps=q['source_updates']*2048,
                                   budget_update=point['update'],budget_total_steps=point['total_steps'],budget_unused_steps=rules()['experience_budget']-point['total_steps'],
                                   rejected_blocks=sum(not d['accepted'] for d in rr['decisions']),reset_partial_episodes=sum(d['discarded_partial_episodes'] for d in rr['resets']),
                                   training_falls=sum(a['terminated'] for a in rr['training_episodes']),seconds=rr['seconds']))
            provenance.append(dict(**context,path=str(folder.relative_to(ROOT)),manifest_sha256=sha(folder/'manifest.json'),source_sha256=q['checkpoint_sha256']))
    summary=[]
    for method in ['R',*rules()['methods']]:
        for endpoint in (['reference'] if method=='R' else ['final','budget']):
            rs=[r for r in metrics if r['method']==method and r['endpoint']==endpoint]
            if not rs:continue
            ms=[r for r in matched if r['method']==method and r['endpoint']==endpoint and r['valid']]
            es=[r for r in experience if r['method']==method]
            summary.append(dict(method=method,endpoint=endpoint,qualified_seeds=len(rs),planned_seeds=len(selected),
                                **{k:float(np.mean([r[k] for r in rs])) for k in ['success','fall','survival_seconds','distance','goal_fraction','motor_torque_square','mechanical_abs_work']},
                                point_passing_seeds=sum(r['point_pass'] for r in rs),wilson_passing_seeds=sum(r['wilson_pass'] for r in rs),
                                matched_valid_seeds=len(ms),matched_torque_square=float(np.mean([r['matched_torque_square'] for r in ms])) if ms else '',
                                matched_mechanical_power=float(np.mean([r['matched_mechanical_power'] for r in ms])) if ms else '',
                                mean_actual_suffix_cost=float(np.mean([r['total_suffix_steps'] if endpoint=='final' else r['budget_total_steps'] for r in es])) if es else 0.,
                                mean_budget_update=float(np.mean([r['budget_update'] for r in es])) if es else 0.))
    pairs=[]
    for method,reference in [('G3','G2'),('G5','G4'),('G2','G1'),('G0','G1'),('G3','G1'),('G5','G1')]:
        for endpoint in ['final','budget']:
            for metric in ['success','fall','goal_fraction','distance','motor_torque_square','mechanical_abs_work','matched_torque_square','matched_mechanical_power']:
                source=matched if metric.startswith('matched') else metrics
                pick=lambda m:{r['seed']:r[metric] for r in source if r['method']==m and r['endpoint']==endpoint and r[metric]!=''}
                a,b=pick(method),pick(reference);seeds=sorted(a.keys()&b.keys());delta=np.asarray([a[s]-b[s] for s in seeds]);n=len(delta)
                mean=float(delta.mean()) if n else '';half=float(T95[n-1]*delta.std(ddof=1)/np.sqrt(n)) if n>1 else None
                pairs.append(dict(method=method,reference=reference,endpoint=endpoint,metric=metric,paired_seeds=n,seed_ids=' '.join(map(str,seeds)),
                                  mean_difference=mean,unadjusted_t95_low=mean-half if half is not None else '',unadjusted_t95_high=mean+half if half is not None else ''))
    tables=dict(acquisition=acquisition,source_costs=source_costs,qualification_attempts=qualifications,summary=summary,seed_metrics=metrics,
                paired_differences=pairs,matched_speed=matched,episodes=episodes,speed_bins=bins,experience=experience,cost_ledger=ledger,
                decisions=decisions,monitors=monitors,audit_experience=audit_experience,audit_map=plan)
    if (raw/'development_experience.json').is_file():tables['development_experience']=json.loads((raw/'development_experience.json').read_text())
    return tables,provenance,resets


def analyze(raw,out):
    out.mkdir(parents=True,exist_ok=False);tables,provenance,resets=build(raw)
    for name,rows in tables.items():table(out/f'{name}.csv',rows)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2));(out/'resets.json').write_text(json.dumps(resets,indent=2))
    acquired=sum(r['eligible'] for r in tables['acquisition']);planned=len(tables['acquisition'])
    lines=['# A2の性能余裕と更新棄却：独立seed確認','',f'事前固定した新規{planned}seedのうち{acquired}seedが起点の取得基準を満たしました。取得失敗は別seedに交換せず、全計画seedの分母に残します。以下の方策平均は適格起点を取得できたseedに条件付けた値です。','']
    for endpoint,title in [('final','同主学習予算：128更新'),('budget','同総経験上限：後半32万step')]:
        lines += [f'## {title}','','| 方式 | 成功率 | 転倒率 | トルク二乗積分 | 絶対機械仕事 | 点推定合格seed | Wilsonも合格 | 実使用経験/seed |','| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in tables['summary']:
            if r['endpoint']==endpoint:
                lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall']:.2%} | {r['motor_torque_square']:.1f} | {r['mechanical_abs_work']:.1f} | {r['point_passing_seeds']}/{acquired}（計画{planned}） | {r['wilson_passing_seeds']}/{acquired} | {r['mean_actual_suffix_cost']:.0f} |")
    lines += ['','## 機構と評価','',
              'G0/G1は.1/.3固定、G2/G3は最大.3の余裕制御で棄却なし/あり、G4/G5は最大1の余裕制御で棄却なし/ありです。主要な対応比較はG3−G2、G5−G4で、重み制御と棄却の効果を分けます。G2/G4でも64件判定を行い重みを決めるため、判定費用を等しく計上しています。',
              '', '合格は成功率95%以上・転倒率5%以下・密なgoal_fractionが資格確認平均の95%以上。確率的Actorのみ、最終128エピソードの点推定と95%Wilson区間を併記します。区間の基準には成功率下限・転倒率上限を使用し、密な目的は標本平均です。選択を繰り返した際の保証ではありません。',
              '', '同経験上限では収集・共通監査・判定費用の台帳だけで最後の8更新checkpointを選びます。成績で選ばず、残予算と到達更新数を公開します。事前技能取得・最終監査の費用は別計上です。最終と同予算が同じcheckpointなら監査を再利用し、独立標本として加算しません。',
              '', '同速度域は世界速度.75〜1.25m/s・|pitch|≤.5、共通起点Rの2速度帯重みで集約します。各帯100step未満は欠測で、対応差の標本数も併記します。速度固定の因果介入ではなく、絶対機械仕事は消費電力ではありません。',
              '', '棄却は方策・Critic・正規化・Adam・乱数を戻し、未保存のBox2D世界を新seedでresetする複合処理です。棄却そのものと物理resetの効果は分離していません。強制棄却の実装テストは自然発生した技能喪失防止の証拠に含めません。']
    for method in ['G2','G3','G4','G5']:
        ds=[d for d in tables['decisions'] if d['method']==method]
        lines.append(f"\n- {method}：判定{len(ds)}回、自然な棄却{sum(not r['accepted'] for r in ds)}回。")
    a=tables['acquisition'];e=tables['experience'];au=tables['audit_experience']
    lines += ['','## 費用と限界','',
              f"技能取得の主学習{sum(r['training_steps'] for r in a):,}step・共通監査{sum(r['monitor_steps'] for r in a):,}step・資格確認{sum(r['qualification_steps'] for r in a):,}step。後半の主学習{sum(r['training_steps'] for r in e):,}step・共通監査{sum(r['monitor_steps'] for r in e):,}step・重み/採否判定{sum(r['selection_steps'] for r in e):,}stepです。共有起点を6回取得したようには計上しません。",
              '',f"最終評価の論理条件は{len(tables['audit_map'])}件、実際の独立評価プールは{len(au)}件・{sum(r['episodes'] for r in au):,}エピソード・{sum(r['executed_steps'] for r in au):,}stepです。方式間は共通乱数の対応比較なので、すべての条件が相互に独立という意味ではありません。",
              '', '主学習128更新での比較と、同経験上限での比較は異なる問いです。余裕制御の方式は後者で更新数が少なくなる場合があります。全seed結果・未補正対応t区間を公開し、多重比較・取得時の選択・有限標本監査の限界を残します。今回は固定速度平地だけで、可変指令・階段・G1・Primal-Dual改良の一般性は検証していません。',
              '', '[プロトコル](../README.md)・[取得](acquisition.csv)・[seed別](seed_metrics.csv)・[対応差](paired_differences.csv)・[同速度域](matched_speed.csv)・[判定](decisions.csv)・[費用台帳](cost_ledger.csv)・[経験](experience.csv)・[監査の再利用](audit_map.csv)']
    if 'development_experience' in tables:
        lines += ['', '小規模試行・強制棄却など開発検証の経験はdevelopment_experience.csvに分離し、独立seedの科学比較へ混ぜません。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
