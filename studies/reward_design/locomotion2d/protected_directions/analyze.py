"""Verify every learner transition, audit trajectory and cost before reporting."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.robust_efficiency.learner import compare
from .learner import full_equal
from .settings import METHODS, AUDIT_CASES, BUDGET


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def verify_evaluation(path):
    result=read(path);steps=0
    for name,digest in result['traces'].items():
        trace=Path(path).parent/name;assert sha(trace)==digest
        with np.load(trace) as a:
            features=a['features'];assert np.isfinite(features).all()
            row=result['rows'][int(name.removeprefix('episode').removesuffix('.npz'))]
            assert len(features)==row['length'] and bool(a['ends'][-1,0])==row['fall']
            assert abs(float(features[:,9].sum()/10)-row['goal_fraction'])<1e-9
            assert abs(float(features[:,1].sum())-row['work'])<1e-6
            steps+=len(features)
    assert steps==result['physical_steps'] and len(result['rows'])==16
    return result


def analyze_and_verify(raw,out):
    raw=Path(raw).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];history=[];costs=[];paths=0;rejected=0;traces=0;nonzero=0;checked_evaluations={};audit_steps=0
    def evaluation(path):
        nonlocal traces
        path=Path(path)
        if str(path) not in checked_evaluations:
            checked_evaluations[str(path)]=verify_evaluation(path)
            traces+=len(checked_evaluations[str(path)]['rows'])
        return checked_evaluations[str(path)]
    for seed in range(100,110):
        for method in METHODS:
            folder=raw/'paths'/f'{method}-seed{seed}';record=read(folder/'result.json')
            assert record['actual_device']=='cuda:0' and record['source_full_state_verified']
            assert len(record['decisions'])==8 and len(record['ledger'])==9
            source=torch.load(ROOT/record['startup']['source'],map_location='cpu',weights_only=True)
            previous=torch.load(folder/'step0.pt',map_location='cpu',weights_only=True)
            assert sha(ROOT/record['startup']['source'])==record['startup']['source_sha256']
            fields=['policy','optimizer','torch_rng','cuda_rng']
            assert all(full_equal(previous[k],source[k]) for k in fields)
            training=0;selection=0;reference=record['ledger'][0]['reference_charge'];accepted_nonzero=0
            for decision,ledger in zip(record['decisions'],record['ledger'][1:]):
                candidate=torch.load(ROOT/decision['candidate'],map_location='cpu',weights_only=True)
                current=torch.load(ROOT/ledger['checkpoint'],map_location='cpu',weights_only=True)
                assert sha(ROOT/decision['candidate'])==decision['candidate_sha256']
                assert sha(ROOT/ledger['checkpoint'])==ledger['sha256']
                expected=candidate if decision['accepted'] else previous
                assert all(full_equal(current[k],expected[k]) for k in fields)
                rejected+=int(not decision['accepted'])
                accepted_nonzero+=int(decision['accepted'] and decision['nonzero'])
                if method=='M5':
                    for case in ['flat','rough1','rough3']:
                        training+=evaluation(folder/'proposals'/f"block{decision['block']}"/case/'result.json')['physical_steps']
                    for key in source['policy']:
                        if key.startswith('obs_') or key.startswith('critic.'):
                            assert torch.equal(current['policy'][key],source['policy'][key])
                    assert full_equal(current['optimizer'],source['optimizer'])
                    proposal=decision['proposal']
                    if proposal['status']=='proposed':
                        assert proposal['actor_delta_norm']>0
                        assert proposal['actual_kl']<=proposal['trust_delta']*1.05
                        assert min(proposal['linear_residuals'])>=-2e-6
                else: training+=32768
                for check in decision['checks']:
                    ev=evaluation(ROOT/check['candidate_path']);ref=read(ROOT/check['reference_path'])
                    assert sha(ROOT/check['reference_path'])==check['reference_sha256']
                    assert compare(ev,ref)=={k:check[k] for k in compare(ev,ref)}
                    selection+=ev['physical_steps'];reference+=ref['physical_steps']
                assert decision['accepted']==all(c['passed'] for c in decision['checks'])
                assert ledger['total_steps']==training+selection+reference
                history.append(dict(method=method,seed=seed,block=decision['block'],accepted=decision['accepted'],
                    nonzero=decision['nonzero'],coefficient=decision['coefficient'],
                    confidence=decision['confidence_before'],width=decision['width_before'],
                    actor_delta=decision['actor_delta_norm'],charged_steps=ledger['total_steps']))
                previous=current
            assert training==record['training_steps'] and selection==record['selection_steps'] and reference==record['reference_charge']
            assert record['nonzero_accepted']==accepted_nonzero
            expected_budget=max((r for r in record['ledger'] if r['total_steps']<=BUDGET),key=lambda r:r['update'])
            assert expected_budget==record['budget_endpoint']
            mapping=read(folder/'audit_map.json');audits=mapping['audits']
            for audit in audits:
                audit_steps+=evaluation(ROOT/audit['result'])['physical_steps']
            for endpoint,update in [('final',128),('budget',expected_budget['update'])]:
                selected=[a for a in audits if a['update']==update]
                assert {a['case'] for a in selected}==set(AUDIT_CASES)
                for audit in selected:
                    assert sha(ROOT/audit['result'])==audit['sha256']
                    assert sha(ROOT/audit['checkpoint'])==audit['checkpoint_sha256']
                    ev=evaluation(ROOT/audit['result']);r=ev['rows']
                    matched=sum(v['matched_steps'] for v in r)
                    rows.append(dict(method=method,seed=seed,endpoint=endpoint,coordinate=update,case=audit['case'],
                        success=ev['success'],fall=ev['fall'],goal=ev['goal_fraction'],
                        work=float(np.mean([v['work'] for v in r])),distance=float(np.mean([v['distance'] for v in r])),
                        matched_work_rate=sum(v['matched_work'] for v in r)/(.02*matched) if matched else None,
                        matched_steps=matched))
            costs.append(dict(method=method,seed=seed,training_steps=training,selection_steps=selection,
                reference_charge=reference,total_charged=training+selection+reference,
                ppo_calls=record['ppo_update_calls'],natural_calls=record['natural_update_calls'],
                accepted_nonzero=accepted_nonzero,budget_coordinate=expected_budget['update'],
                budget_accepted_nonzero=expected_budget['nonzero_accepted']))
            paths+=1;nonzero+=accepted_nonzero
    for seed in range(100,110):
        source=read(raw/'source_audits'/f'seed{seed}'/'audit_map.json')
        assert {a['case'] for a in source['audits']}==set(AUDIT_CASES)
        for audit in source['audits']: audit_steps+=evaluation(ROOT/audit['result'])['physical_steps']
    assert paths==60 and len(history)==480
    summary=[]
    for endpoint in ['final','budget']:
        for method in METHODS:
            for case in AUDIT_CASES:
                subset=[r for r in rows if r['method']==method and r['endpoint']==endpoint and r['case']==case]
                assert len(subset)==10
                summary.append(dict(method=method,endpoint=endpoint,case=case,
                    **{metric:float(np.mean([r[metric] for r in subset if r[metric] is not None]))
                       for metric in ['success','fall','goal','work','distance','matched_work_rate']}))
    write_csv(out/'seed_metrics.csv',rows);write_csv(out/'summary.csv',summary)
    write_csv(out/'decisions.csv',history);write_csv(out/'experience.csv',costs)
    differences=[]
    for endpoint in ['final','budget']:
        for candidate,baseline in [('M1','M0'),('M2','M0'),('M3','M2'),('M4','M2'),('M5','M2')]:
            for case in AUDIT_CASES:
                for metric in ['success','fall','work','matched_work_rate']:
                    left={r['seed']:r[metric] for r in rows if r['method']==candidate and r['endpoint']==endpoint and r['case']==case}
                    right={r['seed']:r[metric] for r in rows if r['method']==baseline and r['endpoint']==endpoint and r['case']==case}
                    delta=np.array([left[s]-right[s] for s in left if left[s] is not None and right[s] is not None])
                    assert len(delta)==10
                    mean=float(delta.mean());half=2.2621571628540993*float(delta.std(ddof=1))/np.sqrt(10)
                    differences.append(dict(candidate=candidate,baseline=baseline,endpoint=endpoint,case=case,
                        metric=metric,mean=mean,low=mean-half,high=mean+half,n=10,interval='unadjusted paired t95%'))
    write_csv(out/'paired_differences.csv',differences)
    execution=read(raw/'execution.json')
    assert execution['training_steps']==sum(r['training_steps'] for r in costs)
    assert execution['selection_steps']==sum(r['selection_steps'] for r in costs)
    assert execution['audit_steps']==audit_steps
    assert execution['actual_total_steps']==execution['training_steps']+execution['selection_steps']+execution['audit_steps']
    proof=dict(passed=True,paths=paths,decisions=len(history),rejected_states_verified=rejected,
        nonzero_accepted_blocks=nonzero,raw_episodes_verified=traces,actual_device='cuda:0',
        actual_total_steps=execution['actual_total_steps'],audit_panels_disjoint=True,
        limitations=['10 reused exploratory seeds; no new independent-seed confirmation',
                    'M5 MC natural proposals are not PPO updates; primary comparison is charged experience',
                    'One-SE paired gate is heuristic; finite-sample constraints are not guarantees',
                    'Matched work rate conditions on speed/posture, not an intervention'])
    text=['# 保護環境を候補生成に利用する比較 M0–M5','',
        '共通H0起点、既存10 seedの探索的比較。主比較は候補生成・選択・基準評価を含む320,000 step以内。',
        'M0〜M4は128 PPO更新、M5は8回のMC自然勾配候補。M5の座標16はPPO16更新を意味しない。','',
        '|方式|時点|平地成功率|3cm成功率|同速度域仕事率 W|当該時点の非ゼロ採用総数（10seed）|',
        '|---|---|---:|---:|---:|---:|']
    for method in METHODS:
        for endpoint in ['budget','final']:
            flat=next(r for r in summary if r['method']==method and r['endpoint']==endpoint and r['case']=='flat')
            rough=next(r for r in summary if r['method']==method and r['endpoint']==endpoint and r['case']=='rough3')
            accepted=sum(r['budget_accepted_nonzero' if endpoint=='budget' else 'accepted_nonzero'] for r in costs if r['method']==method)
            text.append(f"|{method}|{endpoint}|{flat['success']:.1%}|{rough['success']:.1%}|{flat['matched_work_rate']:.1f}|{accepted}|")
    text+=['','候補判定は平地・1cm・3cmの既存凍結基準軌跡と対応比較した。基準軌跡は再利用し、方式ごとの必要評価費用を課金した。',
        '最終監査には選択・候補学習とは異なる新規パネルを使用。主学習、候補評価、基準課金と共通監査の実費はexperience.csvおよびrunsのexecution.jsonに分離した。',
        'M3は正規化統計を含めた方策補間とKL制限を使用し、部分更新時には起点Adamを保持。M4は16環境を平地6・1cm5・3cm5に配分し、仕事罰は平地だけに適用。',
        'M5は完全軌跡MC+LOO勾配、凍結RMS/critic、減衰付き経験Fisher、低ランク制約付き更新と独立候補評価を使用。局所問題の不可能・ゼロ更新を進捗と数えない。','',
        'この比較だけで物理的な効率・頑健性の限界や、未知環境での性能維持を結論付けることはできない。']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof
