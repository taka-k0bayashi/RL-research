import csv, json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.efficiency_transfer.analyze_results import table
from .audit import specs, key, summarize
from .run_experiment import ROOT, HERE, sha


def path_for(raw, method, seed):
    if method in ['E0', 'E1']:
        return ROOT/'runs/locomotion2d-efficiency/paths'/f"{'D0' if method=='E0' else 'D3'}-seed{seed}"
    return raw/'paths'/f'{method}-seed{seed}'


def wilson(k, n):
    p = k/n; z = 1.95996398454; den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(max(0., center-half)), float(min(1., center+half))


def build(raw):
    episodes=[]; bins=[]; metrics=[]; audits=[]; curves=[]; experience=[]; decisions=[]; resets=[]; provenance=[]
    for spec in specs():
        folder=raw/'audit'/key(spec); ep, bs=summarize(folder); episodes+=ep; bins+=bs
        meta=json.loads((folder/'audit.json').read_text())
        audits.append(dict(**spec,episodes=meta['episodes'],executed_steps=meta['executed_steps'],seconds=meta['seconds'],checkpoint=meta['checkpoint']))
        fields=[k for k in ep[0] if k not in ['method','seed','noise','episode']]
        r=dict(**spec,episodes=len(ep),**{k:float(np.mean([a[k] for a in ep])) for k in fields})
        r['success_wilson_low']=wilson(sum(a['success'] for a in ep),len(ep))[0]
        r['fall_wilson_high']=wilson(sum(a['fall'] for a in ep),len(ep))[1]
        q=json.loads((raw/'qualification'/f"seed{spec['seed']}.json").read_text())
        r['dense_floor']=q['dense_floor'] if not spec['method'].startswith('E') else ''
        r['point_pass']=r['success']>=.95 and r['fall']<=.05 and (r['dense_floor']=='' or r['goal_fraction']>=r['dense_floor'])
        r['wilson_pass']=r['success_wilson_low']>=.95 and r['fall_wilson_high']<=.05 and (r['dense_floor']=='' or r['goal_fraction']>=r['dense_floor'])
        metrics.append(r)
    matched=[]
    for spec in specs():
        reference='E0' if spec['method'].startswith('E') else 'R'
        pick=lambda m:sorted([r for r in bins if r['method']==m and r['seed']==spec['seed'] and r['noise']==spec['noise'] and r['upright'] and r['bin'] in [4,5]],key=lambda r:r['bin'])
        own, ref=pick(spec['method']),pick(reference); valid=all(r['steps']>=100 for r in own+ref); total=sum(r['steps'] for r in ref)
        weights=[r['steps']/total if total else 0. for r in ref]
        matched.append(dict(**spec,reference=reference,valid=valid,bin_075_steps=own[0]['steps'],bin_100_steps=own[1]['steps'],
                            reference_075_weight=weights[0],reference_100_weight=weights[1],
                            matched_torque_square=sum(w*r['mean_torque_square'] for w,r in zip(weights,own)) if valid else '',
                            matched_mechanical_power=sum(w*r['mean_power'] for w,r in zip(weights,own)) if valid else ''))
    prefixes={}
    for phase in ['E','F']:
        for i in range(6):
            method=f'{phase}{i}'
            for seed in [0,1,2]:
                path=path_for(raw,method,seed); r=json.loads((path/'result.json').read_text()); reused=method in ['E0','E1']
                prefix=786432 if phase=='F' else (0 if method=='E5' else 524288)
                # Include the historical prefix curve separately, never relabel it a fresh execution.
                if phase=='E' and method!='E5':
                    parent=(ROOT/f'runs/locomotion2d-flat-ground/goal_only-seed{seed}' if method in ['E0','E1'] else
                            ROOT/f"runs/locomotion2d-efficiency/paths/{'C4' if method=='E4' else 'C3'}-seed{seed}")
                    pr=json.loads((parent/'result.json').read_text())
                    for e in pr['evaluations']:curves.append(dict(method=method,seed=seed,phase='historical_prefix',cumulative_update=e['update'],**e))
                for e in r['evaluations']:curves.append(dict(method=method,seed=seed,phase='suffix' if prefix else 'cold',cumulative_update=e['update']+prefix//2048,**e))
                for d in r.get('decisions',[]):
                    decisions.append(dict(method=method,seed=seed,update=d['update'],accepted=d['accepted'],dense_floor=d['dense_floor'],
                                          goal_weight=d['controls'][0],efficiency_weight=d['controls'][1],fall_weight=d['controls'][2],**d['candidate']))
                for d in r.get('reset_log',[]): resets.append(dict(method=method,seed=seed,**d))
                experience.append(dict(method=method,seed=seed,reused=reused,new_updates=0 if reused else r['config']['updates'],
                                       new_training_steps=0 if reused else r['executed_steps'],effective_training_steps=prefix+r['executed_steps'],
                                       historical_prefix_steps=prefix,new_regular_audit_steps=0 if reused else r['audit_steps'],
                                       new_selection_steps=r.get('selection_steps',0),training_falls=sum(a['terminated'] for a in r['training_episodes']),
                                       rejected_blocks=sum(not d['accepted'] for d in r.get('decisions',[])),reset_partial_episodes=sum(d['discarded_partial_episodes'] for d in r.get('reset_log',[])),seconds=r['seconds']))
                provenance.append(dict(method=method,seed=seed,reused=reused,path=str(path.relative_to(ROOT)),manifest_sha256=sha(path/'manifest.json')))
                if prefix:
                    file=json.loads((path/'startup.json').read_text())['source']
                    # E0/E1 refer to old goal256; F's D0prefix itself has a shared goal256 ancestor.
                    prefixes[file]=dict(checkpoint=file,sha256=sha(ROOT/file),effective_prefix_steps=prefix)
    summary=[]
    for method in [*[f'E{i}' for i in range(6)],*[f'F{i}' for i in range(6)],'R']:
        for noise in [0.,1.]:
            rs=[r for r in metrics if r['method']==method and r['noise']==noise]
            summary.append(dict(method=method,noise=noise,seeds=3,**{k:float(np.mean([r[k] for r in rs])) for k in ['success','fall','survival_seconds','distance','goal_fraction','motor_torque_square','mechanical_abs_work']},
                                point_passing_seeds=sum(r['point_pass'] for r in rs),wilson_passing_seeds=sum(r['wilson_pass'] for r in rs)))
    paired=[]
    for phase in ['E','F']:
        for i in range(1,6):
            for field in ['success','fall','goal_fraction','distance','motor_torque_square','mechanical_abs_work']:
                a=[r[field] for r in metrics if r['method']==f'{phase}{i}' and r['noise']==1.]
                b=[r[field] for r in metrics if r['method']==f'{phase}0' and r['noise']==1.]
                delta=np.asarray(a)-np.asarray(b); mean=float(delta.mean()); half=float(4.30265273*delta.std(ddof=1)/np.sqrt(3))
                paired.append(dict(method=f'{phase}{i}',reference=f'{phase}0',metric=field,mean_difference=mean,unadjusted_t95_low=mean-half,unadjusted_t95_high=mean+half))
    qualification=[json.loads((raw/'qualification'/f'seed{s}.json').read_text()) for s in [0,1,2]]
    qualification_rows=[dict(seed=q['seed'],eligible=q['eligible'],dense_floor=q['dense_floor'],**q['evaluation']) for q in qualification]
    tables=dict(episodes=episodes,speed_bins=bins,seed_metrics=metrics,matched_speed=matched,summary=summary,paired_differences=paired,
                experience=experience,audit_experience=audits,evaluation=curves,decisions=decisions,source_qualification=qualification_rows,
                prefix_inventory=list(prefixes.values()))
    if (raw/'development_experience.json').is_file():
        tables['development_experience']=json.loads((raw/'development_experience.json').read_text())
    # A no-rejection outcome still has a real, empty reset table rather than invented rows.
    return tables,provenance,resets


def analyze(raw, out):
    out.mkdir(parents=True,exist_ok=False); tables,provenance,resets=build(raw)
    for name,rows in tables.items():table(out/f'{name}.csv',rows)
    (out/'resets.json').write_text(json.dumps(resets,indent=2));(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    lines=['# A2の段階導入と性能保護付き効率化','','E群は累計384更新、F群は技能を再確認した共通384更新方策から追加128更新です。3seedの診断で、E群とF群を同予算として比較しません。','']
    for phase in ['E','F']:
        lines += [f'## {phase}群','','| 方法 | 成功率 | 転倒率 | 前進m | トルク二乗積分 | 絶対機械仕事 | 点推定合格seed | Wilsonも合格 |','| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in tables['summary']:
            if r['method'].startswith(phase) and r['noise']==1.:
                lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall']:.2%} | {r['distance']:.3f} | {r['motor_torque_square']:.1f} | {r['mechanical_abs_work']:.1f} | {r['point_passing_seeds']}/3 | {r['wilson_passing_seeds']}/3 |")
    exp=tables['experience']; lines+=['','## 評価基準・計測・費用','',
        'E0目的継続、E1目的→A3×.3、E2行動変化を継続、E3行動変化→A3×.3、E4加速度＋行動変化→A3×.3、E5最初からA3×.3。E0/E1と初期256更新checkpointは既存結果を再利用しています。E2〜E4は同じreset境界を使用し、E5は冷開始から継続するため、この境界の差も限界です。',
        '', 'F0目的継続、F1/F2/F3はA3×.1/.3/1、F4は密な性能と転倒率を制約にしたPrimal-Dual、F5は性能余裕による重み制御と8更新ブロックの採否です。定義・乗数初期値・学習率は[プロトコル](../README.md)参照。F0〜F3には通常監査のみを使い、F4/F5の判定費用は追加費用として別計上します。',
        '', '合格は成功率95%以上・転倒率5%以下、F群はさらに密なgoal_fractionが独立事前参照平均の95%以上です。Wilsonは成功率下限と転倒率上限について95%二側区間を使用。最終128エピソードからの点推定合格と統計区間による合格は別です。繰り返し選択による統計的保証はありません。',
        '', f"新規{sum(not r['reused'] for r in exp)}経路・{sum(r['new_updates'] for r in exp):,}更新・{sum(r['new_training_steps'] for r in exp):,}主学習step。学習中監査{sum(r['new_regular_audit_steps'] for r in exp):,}step、F判定{sum(r['new_selection_steps'] for r in exp):,}step、事前資格確認{sum(r['executed_steps'] for r in tables['source_qualification']):,}step、最終詳細監査{sum(r['executed_steps'] for r in tables['audit_experience']):,}stepを別計上します。",
        '', f"F5の棄却ブロックは合計{sum(r['rejected_blocks'] for r in exp)}回。棄却経験も主学習・評価費用に含み、未完エピソードのreset破棄はresets.jsonに記録します。全候補が棄却された場合、最終方策が参照と同一になることも正当な結果です。",
        '', 'prefix_inventoryは参照checkpointの有効累計経験で、祖先を含むprefix同士を足して独立実行費用とは呼びません。共有goal256は3seed各524,288step、C3/C4の256更新は各3seed524,288step、F起点D0の追加128更新は3seed各262,144stepというDAGで一度だけ計上します。E0/E1の再利用suffixも新規実行には含めません。',
        '', '同速度域は世界速度.75〜1.25m/s・|pitch|≤.5、2速度帯を参照E0/Rの共通重みで集約します。各帯100step未満は欠測。観測条件付けであり、強制速度の因果介入ではありません。機械仕事は5msモータートルクと関節速度からの絶対仕事の台形近似で、消費電力ではありません。',
        '', '全NN推論・学習はCUDA、Box2DはCPU逐次16環境。方策・Critic・正規化・Adam・CPU/CUDA乱数は共通sourceから復元。Box2D世界は新規resetで、厳密な物理resumeではありません。F4の可変合成報酬Criticには推定誤差があり、転倒信号はγ=.99で割引された終端罰、乗数の目標は非割引の独立転倒率です。密な性能も監査では非割引、Actorでは既存の割引GAEなので、厳密な非割引確率制約のPrimal-Dualではなく代理更新です。F5の有限標本採否には誤採用・誤棄却があり得ます。一般的な性能維持・収束・安全性は保証しません。',
        '', '[seed別](seed_metrics.csv)・[同速度域](matched_speed.csv)・[対応差](paired_differences.csv)・[選択](decisions.csv)・[経験](experience.csv)・[学習曲線](evaluation.csv)・[参照資格](source_qualification.csv)']
    if 'development_experience' in tables:
        dev=tables['development_experience'];total=sum(sum(r[k] for k in ['training_steps','regular_audit_steps','selection_steps','detailed_audit_steps','extra_qualification_steps']) for r in dev)
        lines += ['',f'実装検証・不具合再現・修正後試行に追加で使用した経験は{total:,}stepです。[開発時の経験](development_experience.csv)に分離し、30本の科学比較や独立監査に混ぜません。重複した同一乱数の資格確認は独立標本数に加算しません。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({f.name:sha(f) for f in out.iterdir() if f.is_file()},indent=2))
