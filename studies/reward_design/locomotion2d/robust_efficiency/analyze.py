"""Final and charged-experience endpoints; shared bank counted once in actual costs."""
import json
from pathlib import Path
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,mean,interval
from .settings import *

METRICS=['success','fall','goal_fraction','distance','body_rmse','work','torque_square','matched_power','matched_torque_square']


def summarize(rows):
    result={k:mean([r[k] for r in rows]) for k in METRICS if k not in ['matched_power','matched_torque_square']}
    support=sum(r['matched_steps'] for r in rows);result['matched_steps']=support
    result['matched_power']=sum(r['matched_work'] for r in rows)/(.02*support) if support else None
    result['matched_torque_square']=sum(r['matched_torque_square'] for r in rows)/(.02*support) if support else None
    return result


def analyze(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    episodes=[];seeds=[];decisions=[];costs=[];provenance=[]
    for seed in range(100,110):
        for method in ['H0']+METHODS:
            folder=raw/'source_audits'/f'seed{seed}' if method=='H0' else raw/'paths'/f'{method}-seed{seed}'
            map_path=folder/'audit_map.json';audit=json.loads(map_path.read_text())
            provenance.append(dict(path=str(map_path.relative_to(ROOT)),sha256=sha(map_path)))
            if method!='H0':
                train_path=folder/'result.json';r=json.loads(train_path.read_text())
                provenance.append(dict(path=str(train_path.relative_to(ROOT)),sha256=sha(train_path)))
                decisions.extend(dict(method=method,seed=seed,**{k:v for k,v in d.items() if k!='checks'},checks=json.dumps(d['checks'])) for d in r['decisions'])
                costs.append(dict(method=method,seed=seed,training_steps=r['training_steps'],selection_steps=r['selection_steps'],reference_charge=r['reference_charge'],
                    standalone_charged_steps=r['total_charged_steps'],budget_update=audit['budget_update'],
                    accepted=sum(d['accepted'] for d in r['decisions']),rejected=sum(not d['accepted'] for d in r['decisions'])))
            for endpoint in (['source'] if method=='H0' else ['final','budget']):
                update=None if method=='H0' else audit[endpoint+'_update']
                for a in audit['audits']:
                    if method!='H0' and a['update']!=update:continue
                    path=ROOT/a['result'];assert sha(path)==a['sha256'];ev=json.loads(path.read_text())
                    provenance.append(dict(path=a['result'],sha256=a['sha256']))
                    context=dict(method=method,seed=seed,endpoint=endpoint,case=a['case'],update=update)
                    episodes.extend(dict(**context,**r) for r in ev['rows'])
                    seeds.append(dict(**context,**summarize(ev['rows'])))
    summary=[];differences=[]
    for method in ['H0']+METHODS:
        for endpoint in (['source'] if method=='H0' else ['final','budget']):
            for case in AUDIT_CASES:
                rr=[r for r in seeds if (r['method'],r['endpoint'],r['case'])==(method,endpoint,case)];assert len(rr)==10
                record=dict(method=method,endpoint=endpoint,case=case,seeds=10)
                for k in METRICS:
                    values=[r[k] for r in rr if r[k] is not None];lo,hi=interval(values)
                    record.update({k:mean(values),k+'_ci_low':lo,k+'_ci_high':hi,k+'_seeds':len(values)})
                summary.append(record)
    lookup={(r['method'],r['endpoint'],r['case'],r['seed']):r for r in seeds}
    for endpoint in ['final','budget']:
        for case in AUDIT_CASES:
            for a,b in [('L1','L0'),('L2','L1'),('L3','L2'),('L4','L3'),('L3','L1'),('L4','L1')]:
                for k in METRICS:
                    values=[lookup[a,endpoint,case,s][k]-lookup[b,endpoint,case,s][k] for s in range(100,110)
                        if lookup[a,endpoint,case,s][k] is not None and lookup[b,endpoint,case,s][k] is not None]
                    lo,hi=interval(values);differences.append(dict(endpoint=endpoint,case=case,contrast=f'{a}-{b}',metric=k,
                        seeds=len(values),difference=mean(values),ci_low=lo,ci_high=hi))
    for name,rows in [('episodes',episodes),('seed_metrics',seeds),('summary',summary),('paired_differences',differences),('decisions',decisions),('experience',costs)]:table(out/f'{name}.csv',rows)
    (out/'provenance.json').write_text(json.dumps(dict(raw=str(raw.relative_to(ROOT)),artifacts=provenance),indent=2))
    execution=json.loads((raw/'execution.json').read_text());(out/'actual_experience.json').write_text(json.dumps(execution,indent=2))
    text=['# A2：複数環境の能力を保護した機械仕事の効率化（L0〜L4）','',
        '共通H0起点の既存10seed、各128更新・262,144主学習stepで、機械仕事の効率化と保護範囲を比較しました。L0は目的のみ、L1は保護なし、L2は平地、L3は平地＋1cm・3cm地形、L4はさらに前後0.6m/s相当の外乱条件を保護します。左右交互接地や絶対pitchの条件は使っていません。']
    for endpoint in ['final','budget']:
        text+=['',f'## {endpoint}：平地と未使用地形・外乱','',
            '| 方式 | 平地成功率 | 2cm成功率 | 3cm成功率 | 5cm成功率 | 前外乱0.9非転倒率 | 後外乱0.9非転倒率 | 平地の同速度域仕事率 W |','| --- | --- | --- | --- | --- | --- | --- | --- |']
        for method in METHODS:
            get=lambda c:next(r for r in summary if (r['method'],r['endpoint'],r['case'])==(method,endpoint,c))
            power=get('flat')['matched_power'];power_text=f'{power:.1f}' if power is not None else 'NA'
            text.append(f"| {method} | {get('flat')['success']:.2%} | {get('rough2')['success']:.2%} | {get('rough3')['success']:.2%} | {get('rough5')['success']:.2%} | {1-get('forward09')['fall']:.2%} | {1-get('backward09')['fall']:.2%} | {power_text} |")
    text+=['','## 選択・費用・解釈','',
        '16更新ごとに新しい16episodeの評価パネルを使い、凍結起点を同じパネルで評価した値と対応比較します。目的return/10秒の差の平均−1標準誤差が−0.05以上、転倒率差の平均＋1標準誤差が0.10以下なら採用します。これはヒューリスティックであり、統計的な性能維持保証ではありません。最終監査は別の乱数・地形位相です。2cm・5cmと5秒時点±0.9外乱は選択には使いません。','',
        '棄却時はActor・Critic・正規化・Adam・Torch CPU/CUDA乱数を復元し、保持する信頼係数を半減します。採用時は1.1倍で上限1へ戻します。信頼係数の下限は1/32です。全方式で16更新ごとに同じ規則で物理環境をresetするため、以前の連続学習J結果とは混合しません。','',
        'budgetは主学習＋候補評価＋必要な起点参照評価を含めた320,000step以下の最後のcheckpointです。最終監査は学習予算外で別計上します。起点参照は研究実行では共有して1回だけ生成し、単独運用費用では方式ごとに必要な参照を課金しています。方式別の課金値を合算して実際の総経験と呼びません。共通の成立確認は研究準備費用として別計上しています。','',
        f"実際の主学習{execution['training_steps']:,}step、候補評価{execution['selection_steps']:,}step、共有参照・成立確認{execution['shared_reference_steps']:,}step、独立監査{execution['audit_steps']:,}step。総経験{execution['actual_total_steps']:,}step、本バッチ{execution['seconds']/60:.1f}分です。",'',
        '同速度域の仕事率は世界速度0.75〜1.25m/sかつ|pitch|≤0.5radの観測時間で仕事を割った値です。学習・採否に使う姿勢条件ではありません。速度帯内部の訪問分布も違い、因果的な速度固定実験でも消費電力でもありません。停止・転倒で小さくなった総仕事を効率改善と同一視しません。','',
        '既存10seedによる探索的な比較で、未補正95%対応t区間はseed単位です。有限の基準環境と評価標本の保護は未知の全環境への保証にはなりません。試行の経験は別表に保存しています。','',
        '[計画](../PROTOCOL.md) / [対応差](paired_differences.csv) / [採否](decisions.csv) / [課金費用](experience.csv) / [実際の総費用](actual_experience.json)']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    pilot=[];pilot_training=0;pilot_physics=0
    for path in sorted((ROOT/'runs/locomotion2d-robust-efficiency').glob('pilot*/**/result.json')):
        r=json.loads(path.read_text())
        if 'case' in r:pilot_physics+=r['physical_steps']
        if 'method' in r and 'training_steps' in r:pilot_training+=r['training_steps']
        pilot.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
            training_steps=r.get('training_steps',0),physical_steps=r.get('physical_steps'),selection_steps=r.get('selection_steps',0)))
    (out/'pilot_experience.json').write_text(json.dumps(dict(records=pilot,actual_training_steps=pilot_training,
        actual_evaluation_steps=pilot_physics,actual_total_steps=pilot_training+pilot_physics,
        note='Evaluation leaves counted once; reference summaries and selection totals are not added twice.'),indent=2))
