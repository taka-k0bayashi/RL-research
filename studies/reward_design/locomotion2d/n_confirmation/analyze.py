"""Verify every learner transition, audit trajectory and cost before reporting."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.robust_efficiency.learner import compare
from .learner import full_equal,METHODS
from studies.reward_design.locomotion2d.protected_directions.settings import AUDIT_CASES, BUDGET


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def verify_evaluation(path,episodes=16):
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
    assert steps==result['physical_steps'] and len(result['rows'])==episodes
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
    for seed in range(200,210):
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
                training+=32768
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
    for seed in range(200,210):
        source=read(raw/'source_audits'/f'seed{seed}'/'audit_map.json')
        assert {a['case'] for a in source['audits']}==set(AUDIT_CASES)
        for audit in source['audits']: audit_steps+=evaluation(ROOT/audit['result'])['physical_steps']
    assert paths==30 and len(history)==240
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
        for candidate,baseline in [('N1','N0'),('N2','N0')]:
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
    assert execution['actual_total_steps']==execution['training_steps']+execution['selection_steps']+execution['audit_steps']+execution['source_steps']
    source_proof=verify_sources(raw,out)
    assert execution['source_steps']==source_proof['source_steps']
    proof=dict(passed=True,paths=paths,decisions=len(history),source_states_verified=source_proof['sources'],rejected_states_verified=rejected,
        nonzero_accepted_blocks=nonzero,raw_episodes_verified=traces,actual_device='cuda:0',
        qualification_verification=source_proof['qualification_verification'],
        actual_total_steps=execution['actual_total_steps'],audit_panels_disjoint=True,
        limitations=['New10seeds200-209; source acquisition eligibility is conditional and fully reported',
                    'Fixed mixed-terrain PPO; fresh qualified H0 sources and acquisition costs reported separately',
                    'Source qualification stored aggregates only; admission and final audits have independently verified raw traces',
                    'Matched work rate conditions on speed/posture, not an intervention'])
    text=['# 複数地形学習 N0–N2の新規seed確認','',
        '新規seed200–209、共通H0を新たに獲得した10seed確認。係数と学習条件は既存N研究から固定。主比較は候補生成・選択・基準評価を含む320,000 step以内。',
        '全方式は8候補×16 PPO更新。N0目的のみ、N1固定0.1倍、N2固定0.3倍は採否判定なし。N3や適応分布は追加しない。','',
        '|方式|時点|平地成功率|3cm成功率|同速度域仕事率 W|当該時点の非ゼロ採用総数（10seed）|',
        '|---|---|---:|---:|---:|---:|']
    for method in METHODS:
        for endpoint in ['budget','final']:
            flat=next(r for r in summary if r['method']==method and r['endpoint']==endpoint and r['case']=='flat')
            rough=next(r for r in summary if r['method']==method and r['endpoint']==endpoint and r['case']=='rough3')
            accepted=sum(r['budget_accepted_nonzero' if endpoint=='budget' else 'accepted_nonzero'] for r in costs if r['method']==method)
            text.append(f"|{method}|{endpoint}|{flat['success']:.1%}|{rough['success']:.1%}|{flat['matched_work_rate']:.1f}|{accepted}|")
    text+=['','学習環境は平地・1cm・3cmの固定分布。全方式は採否判定なし。方式別予算には共通H0の入場評価を課金し、新規起点獲得費用も別途提示する。',
        '最終監査には選択・候補学習とは異なる新規パネルを使用。主学習、候補評価、基準課金と共通監査の実費はexperience.csvおよびrunsのexecution.jsonに分離した。',
        '全方式で16環境を平地6・1cm5・3cm5に配分し、仕事罰は平地だけに適用。',
        '最終監査パネルは既存研究とも分離した。共通起点の獲得費用はsource_costs.csvに別計上。','',
        '初回の最終検証は、旧資格評価に保存されていないrowsを参照して停止した。資格評価は保存された集計・別ファイルとの一致・checkpointハッシュ・パネル・閾値・費用整合性を検証するよう修正し、保存データだけで全検証を再実行した。資格評価の生軌跡照合を行ったとは主張しない。入場評価と最終監査は保存生軌跡を検証した。新規学習・物理実行のやり直しはない。','',
        'この比較だけで物理的な効率・頑健性の限界や、未知環境での性能維持を結論付けることはできない。']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof


def verify_sources(raw,out):
    costs=[];attempts=[]
    for seed in range(200,210):
        folder=Path(raw)/'sources'/f'seed{seed}';meta=read(folder/'result.json')
        assert meta['qualified'] and meta['actual_device']=='cuda:0'
        assert sha(ROOT/meta['checkpoint'])==meta['checkpoint_sha256']
        assert len(meta['attempts']) in [1,2,3] and meta['attempts'][-1]['eligible']
        previous=None;total=0;last_stage=0
        for q,cost in zip(meta['attempts'],meta['source_costs']):
            checkpoint=ROOT/q['checkpoint'];assert sha(checkpoint)==q['checkpoint_sha256']
            stage=cost['stage'];r=read(folder/f'S{stage}'/'result.json')
            assert r['executed_steps']==(stage-last_stage)*2048
            assert len(r['diagnostics'])==stage-last_stage and all(d['actor_delta_norm']>0 for d in r['diagnostics'])
            if previous is not None:
                initial=torch.load(folder/f'S{stage}'/'step0.pt',weights_only=True,map_location='cpu')
                prior=torch.load(previous,weights_only=True,map_location='cpu')
                assert all(full_equal(initial[k],prior[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
            # The inherited qualifier saves aggregate statistics, not per-episode
            # rows. Verify that record and its provenance without inventing rows.
            assert q==read(folder/f'qualification{stage}.json')
            assert q['source_updates']==stage and q['evaluation_seed']==117000000+seed*10000+stage
            assert q['actual_device']=='cuda:0' and q['allocated_bytes']>0
            ev=q['evaluation'];assert ev['episodes']==128
            assert 128<=ev['executed_steps']<=128*500
            assert 0<=ev['success']<=1 and 0<=ev['fall_rate']<=1 and ev['success']+ev['fall_rate']<=1+1e-12
            assert abs(ev['success']*128-round(ev['success']*128))<1e-9
            assert abs(ev['fall_rate']*128-round(ev['fall_rate']*128))<1e-9
            if ev['fall_rate']==0:assert ev['executed_steps']==128*500
            assert q['eligible']==(ev['success']>=.95 and ev['fall_rate']<=.05)
            assert cost['training_steps']==r['executed_steps'] and cost['monitor_steps']==r['monitor_steps']
            assert cost['qualification_steps']==ev['executed_steps']
            total+=sum(cost[k] for k in ['training_steps','monitor_steps','qualification_steps'])
            attempts.append(dict(seed=seed,stage=stage,qualified=q['eligible'],success=ev['success'],fall=ev['fall_rate']))
            previous=checkpoint;last_stage=stage
        h0=read(folder/'H0'/'result.json');assert h0['executed_steps']==262144
        inherited=torch.load(folder/'H0'/'step0.pt',map_location='cpu',weights_only=True)
        prior=torch.load(previous,map_location='cpu',weights_only=True)
        assert all(full_equal(inherited[k],prior[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
        admission=verify_evaluation(folder/'admission'/'result.json',32)
        assert admission['success']>=.8 and admission['fall']<=.2
        assert meta['H0_training_steps']==h0['executed_steps'] and meta['H0_monitor_steps']==h0['monitor_steps']
        total+=h0['executed_steps']+h0['monitor_steps']+admission['physical_steps']
        assert total==meta['source_total_physical_steps']
        costs.append(dict(seed=seed,source_updates=last_stage,H0_updates=128,source_actual_steps=total,
            suffix_steps_per_method=262144,end_to_end_steps_per_method=total+262144))
    write_csv(Path(out)/'source_costs.csv',costs);write_csv(Path(out)/'qualification_attempts.csv',attempts)
    return dict(sources=10,source_steps=sum(r['source_actual_steps'] for r in costs),
        qualification_verification='Stored aggregate records, checkpoint hashes, stage/seed/panel, thresholds and cost consistency; per-episode qualification rows were not saved')
