"""Combine exact reused G controls and new held-out action-trace audits."""
import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.performance_protection.audit import summarize
from studies.reward_design.locomotion2d.performance_protection.analyze_results import wilson
from studies.reward_design.locomotion2d.protection_ablation.analyze_results import table,T95
from .run_experiment import ROOT,HERE,rules,sha

OLD=ROOT/'runs/locomotion2d-protection-ablation'
REUSE={'H1':'G0','H2':'G1','H3':'G5'}


def source_result(raw,method,seed):
    folder=(OLD if method in REUSE else raw)/'paths'/f'{REUSE.get(method,method)}-seed{seed}'
    return folder,json.loads((folder/'result.json').read_text())


def plan(raw):
    oldplan=json.loads((OLD/'audit_map.json').read_text());result=[]
    for seed in rules()['seeds']:
        ref=next(x for x in oldplan if x['seed']==seed and x['method']=='R')
        result.append(dict(ref,folder=str((OLD/'audit'/ref['pool']).relative_to(ROOT)),reused=True))
        for method in rules()['methods']:
            if method in REUSE:
                for row in oldplan:
                    if row['seed']==seed and row['method']==REUSE[method]:
                        result.append(dict(row,method=method,folder=str((OLD/'audit'/row['pool']).relative_to(ROOT)),reused=True))
            else:
                _,r=source_result(raw,method,seed);last=r['ledger'][-1]
                for endpoint,point in [('final',last),('budget',r['budget_endpoint'])]:
                    pool=f"{method}-seed{seed}-{'final' if point['checkpoint']==last['checkpoint'] else endpoint}"
                    result.append(dict(method=method,seed=seed,noise=1.,endpoint=endpoint,pool=pool,update=point['update'],
                                       checkpoint=point['checkpoint'],checkpoint_sha256=point['checkpoint_sha256'],
                                       folder=str((raw/'audit'/pool).relative_to(ROOT)),reused=False))
    return result


def build(raw):
    mapping=plan(raw);episodes=[];bins=[];metrics=[];matched=[];experience=[];decisions=[];ledger=[];provenance=[]
    qualified={q['seed']:q for q in json.loads((OLD/'source_selection.json').read_text())}
    cache={}
    for entry in mapping:
        folder=ROOT/entry['folder']
        if str(folder) not in cache:cache[str(folder)]=summarize(folder)
        eps,bs=cache[str(folder)];ctx=dict(method=entry['method'],endpoint=entry['endpoint'],pool=entry['pool'])
        eps=[dict(row,**ctx) for row in eps];bs=[dict(row,**ctx) for row in bs];episodes+=eps;bins+=bs
        fields=['success','fall','survival_seconds','distance','goal_fraction','motor_torque_square','mechanical_abs_work']
        r=dict(method=entry['method'],seed=entry['seed'],endpoint=entry['endpoint'],update=entry['update'],
               **{k:float(np.mean([a[k] for a in eps])) for k in fields})
        floor=qualified[entry['seed']]['dense_floor'];r['dense_floor']=floor
        r['point_pass']=r['success']>=.95 and r['fall']<=.05 and r['goal_fraction']>=floor
        r['success_wilson_low']=wilson(sum(a['success'] for a in eps),len(eps))[0]
        r['fall_wilson_high']=wilson(sum(a['fall'] for a in eps),len(eps))[1]
        r['wilson_pass']=r['success_wilson_low']>=.95 and r['fall_wilson_high']<=.05 and r['goal_fraction']>=floor
        metrics.append(r)
    for r in metrics:
        def pick(method,endpoint):return sorted([b for b in bins if b['method']==method and b['endpoint']==endpoint and b['seed']==r['seed'] and b['upright'] and b['bin'] in [4,5]],key=lambda b:b['bin'])
        own,ref=pick(r['method'],r['endpoint']),pick('R','reference')
        assert len(own)==len(ref)==2
        valid=all(b['steps']>=100 for b in own+ref);total=sum(b['steps'] for b in ref)
        weights=[b['steps']/total if total else 0 for b in ref]
        m=dict(method=r['method'],seed=r['seed'],endpoint=r['endpoint'],valid=valid)
        for name,field in [('matched_mechanical_power','mean_power'),('matched_torque_square','mean_torque_square')]:
            m[name]=sum(w*b[field] for w,b in zip(weights,own)) if valid else ''
            r[name]=m[name]
        matched.append(m)
    for method in rules()['methods']:
        for seed in rules()['seeds']:
            folder,r=source_result(raw,method,seed);streak=maximum=accepted=0
            for d in r['decisions']:
                streak=0 if d['accepted'] else streak+1;maximum=max(maximum,streak);accepted+=d['accepted']
                decisions.append(dict(method=method,seed=seed,update=d['update'],accepted=d['accepted'],feasible=d['feasible'],
                                      efficiency_weight=d['efficiency_weight'],confidence_before=d.get('confidence_before',1.),confidence_after=d.get('confidence_after',1.),
                                      width_before=d.get('width_before',1.),width_after=d.get('width_after',1.),**d['candidate']))
            experience.append(dict(method=method,seed=seed,reused=method in REUSE,training_steps=r['executed_steps'],monitor_steps=r['monitor_steps'],
                                   selection_steps=r['selection_steps'],total_steps=r['total_suffix_steps'],budget_steps=r['budget_endpoint']['total_steps'],
                                   budget_update=r['budget_endpoint']['update'],accepted_blocks=accepted,rejected_blocks=len(r['decisions'])-accepted,
                                   longest_rejection_streak=maximum,training_falls=sum(a['terminated'] for a in r['training_episodes'])))
            ledger.extend(dict(method=method,seed=seed,**row) for row in r['ledger'])
            provenance.append(dict(method=method,seed=seed,folder=str(folder.relative_to(ROOT)),manifest_sha256=sha(folder/'manifest.json'),reused=method in REUSE))
    summary=[]
    for method in ['R',*rules()['methods']]:
        for endpoint in (['reference'] if method=='R' else ['final','budget']):
            rs=[r for r in metrics if r['method']==method and r['endpoint']==endpoint];es=[e for e in experience if e['method']==method]
            summary.append(dict(method=method,endpoint=endpoint,seeds=len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in ['success','fall','goal_fraction','distance','motor_torque_square','mechanical_abs_work']},
                                matched_valid_seeds=sum(r['matched_mechanical_power']!='' for r in rs),
                                matched_mechanical_power=float(np.mean([r['matched_mechanical_power'] for r in rs if r['matched_mechanical_power']!=''])) if any(r['matched_mechanical_power']!='' for r in rs) else '',
                                point_passing_seeds=sum(r['point_pass'] for r in rs),wilson_passing_seeds=sum(r['wilson_pass'] for r in rs),
                                mean_experience=float(np.mean([e['total_steps' if endpoint=='final' else 'budget_steps'] for e in es])) if es else 0))
    paired=[]
    for method,ref in [('H4','H3'),('H5','H4'),('H4','H2'),('H5','H2'),('H2','H0'),('H1','H0')]:
        for endpoint in ['final','budget']:
            for key in ['success','fall','goal_fraction','motor_torque_square','mechanical_abs_work','matched_mechanical_power','matched_torque_square']:
                def pick(m):return {r['seed']:r[key] for r in metrics if r['method']==m and r['endpoint']==endpoint and r[key]!=''}
                a,b=pick(method),pick(ref);seeds=sorted(a.keys()&b.keys());delta=np.array([a[s]-b[s] for s in seeds]);n=len(delta)
                mean=float(delta.mean()) if n else '';half=T95[n-1]*delta.std(ddof=1)/np.sqrt(n) if n>1 else None
                paired.append(dict(method=method,reference=ref,endpoint=endpoint,metric=key,paired_seeds=n,mean_difference=mean,
                                   unadjusted_t95_low=mean-half if half is not None else '',unadjusted_t95_high=mean+half if half is not None else ''))
    return dict(summary=summary,seed_metrics=metrics,matched_speed=matched,paired_differences=paired,experience=experience,
                decisions=decisions,cost_ledger=ledger,episodes=episodes,speed_bins=bins,audit_map=mapping),provenance


def analyze(raw,out):
    tables,provenance=build(raw);out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():table(out/f'{name}.csv',rows)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    lines=['# A2の棄却履歴を利用する効率化：探索的な対応比較','',
           'G研究で問題を発見したseed100〜109を再利用した探索的検証です。新規独立seedでの確認ではありません。H1=G0、H2=G1、H3=G5の条件を再利用し、H0/H4/H5を新たに学習しました。','']
    for endpoint in ['final','budget']:
        lines += [f'## {endpoint}: '+('後半128更新' if endpoint=='final' else '後半32万経験上限'),'','| 方式 | 成功率 | 転倒率 | 合格seed | Wilsonも合格 | 同速度域仕事率 W | 経験/seed |','| --- | --- | --- | --- | --- | --- | --- |']
        for r in tables['summary']:
            if r['endpoint']==endpoint:
                power=f"{r['matched_mechanical_power']:.1f}" if r['matched_mechanical_power']!='' else '欠測'
                lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall']:.2%} | {r['point_passing_seeds']}/10 | {r['wilson_passing_seeds']}/10 | {power} | {r['mean_experience']:.0f} |")
    lines+=['','## 判定履歴','']
    for method in ['H3','H4','H5']:
        es=[e for e in tables['experience'] if e['method']==method]
        lines.append(f"- {method}: 採用{sum(e['accepted_blocks'] for e in es)} / 棄却{sum(e['rejected_blocks'] for e in es)}、seed内の最長連続棄却{max(e['longest_rejection_streak'] for e in es)}。")
    lines+=['','## 解釈と限界','',
            '棄却後の制御変更が働くことと、技能維持・効率改善の優位性は別です。対応差・全seed結果を併記し、点推定だけで方式を選びません。性能条件を満たさない方策の低い仕事量は効率化成功と解釈しません。',
            'H5のKL停止は収集済み状態でのminibatch後判定で、超過・未訪問状態・観測正規化変化まで防ぐ保証はありません。学習率縮小とKL停止は分離していません。採否判定は有限標本であり、逐次評価・多重比較の保証ではありません。',
            '同速度域は世界速度0.75〜1.25m/s・|pitch|≤0.5の二帯を共通起点の頻度で重み付けした観測比較です。各帯100step未満は欠測です。速度固定介入ではなく、絶対機械仕事は消費電力ではありません。',
            '同経験予算checkpointは成績を使わず台帳から選択します。共通事前学習の費用は元研究の取得台帳に残し、方式ごとに再取得したようには計上しません。最終監査・小規模開発試行は学習・選択費用と区別します。',
            '初回はH5のcheckpoint保存形式の検証で停止し、seed100の3条件を保存したうえで修正版で再実行しました。中断分786,432主学習stepと監査・判定費用はinterrupted_experience.csv、開発検証分はdevelopment_experience.csvに別計上します。比較表の条件と混在させません。',
            '', '[プロトコル](../README.md)・[対応差](paired_differences.csv)・[判定](decisions.csv)・[経験](experience.csv)・[seed別](seed_metrics.csv)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
    return tables
