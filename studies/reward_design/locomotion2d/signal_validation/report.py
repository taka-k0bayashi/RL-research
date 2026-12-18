import csv,json
from pathlib import Path
import numpy as np
import torch
from .diagnostics import read,direction,METRICS
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.multiterrain_ablation.analyze import write_csv
from studies.reward_design.locomotion2d.n_confirmation.analyze import verify_evaluation
from studies.reward_design.locomotion2d.protected_directions.learner import full_equal


def table(path):return list(csv.DictReader(Path(path).open(encoding='utf-8')))


def report(raw,out):
    raw=Path(raw);out=Path(out);out.mkdir(parents=True,exist_ok=True);provenance={}
    old=ROOT/'studies/reward_design/locomotion2d/gradient_estimators/results'
    predictions=table(old/'predictions.csv');similarities=table(old/'gradient_similarity.csv')
    provenance[str((old/'predictions.csv').relative_to(ROOT))]=sha(old/'predictions.csv')
    for seed in [100,103,106]:
        for case in ['flat','rough1','rough3']:
            folder=raw/'baseline'/f'seed{seed}-{case}';r=read(folder/'result.json')
            assert r['passed'] and r['episodes']==128 and r['actual_device']=='cuda:0'
            assert r['actor_optimizer_RNG_unchanged'] and not r['B_used_for_baseline'] and r['new_physical_steps']==0
            for path,digest in r['inputs'].items():assert sha(ROOT/path)==digest
            provenance.update(r['inputs']);assert sha(folder/'baseline.npz')==r['baseline_sha256']
            panels=[]
            for record in r['panels']:
                assert sha(ROOT/record['path'])==record['sha256']
                with np.load(ROOT/record['path']) as data:panels.append(data['gradients'].copy())
            assert panels[0].shape[:2]==panels[1].shape[:2]==(128,3)
            for n in [16,64,128]:
                for m,metric in enumerate(METRICS):
                    a,b=[x[:n,m].mean(0) for x in panels];den=np.linalg.norm(a)*np.linalg.norm(b)
                    similarities.append(dict(seed=seed,case=case,n=n,method='O5',metric=metric,
                        cosine=float(a@b/den) if den>1e-12 else None,normA=float(np.linalg.norm(a)),normB=float(np.linalg.norm(b))))
                    for damping in [.01,.1,1.]:
                        u,_=direction(seed,damping);values=panels[1][:n,m]@u;se=float(values.std(ddof=1)/np.sqrt(n))
                        reference=next(x for x in predictions if int(x['seed'])==seed and x['case']==case and x['method']=='O0'
                            and int(x['n'])==n and x['metric']==metric and float(x['damping'])==damping)
                        observed=float(reference['observed']);prediction=float(values.mean())
                        predictions.append(dict(seed=seed,case=case,n=n,method='O5',metric=metric,damping=damping,
                            A_prediction=float(a@u),B_prediction=prediction,observed=observed,SE=se,
                            low=prediction-1.96*se,high=prediction+1.96*se,abs_B_error=abs(prediction-observed),
                            variance_estimate=se*se,variance_times_n=se*se*n,critic_pool_episodes=0,
                            direction_validation_episode_equivalents=16+n+128))
    assert len(predictions)==1458 and len(similarities)==486
    write_csv(out/'predictions.csv',predictions);write_csv(out/'gradient_similarity.csv',similarities)
    summary=[]
    for case in ['flat','rough1','rough3']:
        for metric in METRICS:
            for method in ['O0','O1','O2','O3','O4','O5']:
                selected=[r for r in predictions if r['case']==case and r['metric']==metric and r['method']==method and int(r['n'])==128]
                assert len(selected)==9
                summary.append(dict(case=case,metric=metric,method=method,MAE=float(np.mean([float(x['abs_B_error']) for x in selected])),
                    mean_SE=float(np.mean([float(x['SE']) for x in selected]))))
    write_csv(out/'baseline_summary.csv',summary)
    finite=[];comparison=[];finite_steps=0
    for seed in [100,103,106]:
        for case in ['flat','rough1','rough3']:
            for damping in [.01,.1,1.]:
                folder=raw/'finite'/f'seed{seed}-{case}-d{damping:g}';r=read(folder/'result.json')
                assert r['passed'] and r['episodes']==32 and r['hs']==[1.,.5,.25,.125]
                assert r['actual_device']=='cuda:0' and r['actor_optimizer_RNG_unchanged'] and r['common_random_numbers']
                assert sha(ROOT/r['source'])==r['source_sha256']
                direction(seed,damping);steps=0;by_h={}
                for audit in r['audits']:
                    path=ROOT/audit['result'];assert sha(path)==audit['sha256'];ev=verify_evaluation(path,32)
                    assert ev['panel']==r['panel'];steps+=ev['physical_steps']
                    by_h[audit['h'],audit['sign']]=np.array([[x['goal_fraction'],float(x['fall']),x['work']] for x in ev['rows']])
                    provenance[audit['result']]=audit['sha256']
                assert steps==r['physical_steps'];finite_steps+=steps
                for row in r['rows']:
                    h=row['h'];m=METRICS.index(row['metric']);v=(by_h[h,1][:,m]-by_h[h,-1][:,m])/(2*h)
                    assert np.isclose(v.mean(),row['derivative']) and np.isclose(v.std(ddof=1)/np.sqrt(32),row['SE'])
                    finite.append(row)
                    for p in predictions:
                        if int(p['seed'])!=seed or p['case']!=case or float(p['damping'])!=damping or p['metric']!=row['metric'] or int(p['n'])!=128:continue
                        residual=float(p['B_prediction'])-row['derivative'];se=np.hypot(float(p['SE']),row['SE'])
                        comparison.append(dict(seed=seed,case=case,damping=damping,h=h,metric=row['metric'],method=p['method'],
                            B_prediction=float(p['B_prediction']),central_derivative=row['derivative'],residual=residual,
                            gradient_SE=float(p['SE']),finite_SE=row['SE'],combined_SE=float(se),
                            within_approx_combined_interval=bool(abs(residual)<=1.96*se)))
    assert len(finite)==324 and len(comparison)==1944
    write_csv(out/'finite_differences.csv',finite);write_csv(out/'finite_prediction_comparison.csv',comparison)
    oldp=ROOT/'studies/reward_design/locomotion2d/adaptive_experience/results'
    metrics=table(oldp/'seed_metrics.csv');costs=[]
    for seed in range(200,210):
        folder=raw/'fixed'/'paths'/f'P3-seed{seed}';r=read(folder/'result.json');mapping=read(folder/'audit_map.json')
        assert r['method']=='P3' and r['training_steps']==262144 and r['ppo_update_calls']==128 and r['actual_device']=='cuda:0'
        assert len(r['diagnostics'])==128 and all(d['actor_delta_norm']>0 for d in r['diagnostics'])
        assert r['budget_endpoint']['update']==128 and len(r['allocations'])==8 and len(mapping['audits'])==7
        source=ROOT/r['startup']['source'];assert sha(source)==r['startup']['source_sha256']
        initial=torch.load(folder/'step0.pt',weights_only=True,map_location='cpu');original=torch.load(source,weights_only=True,map_location='cpu')
        assert all(full_equal(initial[k],original[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
        for a in r['allocations']:
            assert a['counts']==a['next_counts']==[5,5,6] and a['importance']==[1.,1.,1.]
            assert np.allclose(a['actual_step_q'],np.array([5,5,6])/16) and a['case_steps']==[10240,10240,12288]
            assert abs(a['effective_flat_penalty']-r['startup']['coefficient'])<1e-12
        for d,checkpoint in zip(r['decisions'],r['ledger'][1:]):
            assert d['accepted'] and d['actor_delta_norm']>0 and sha(ROOT/d['candidate'])==d['candidate_sha256']
            assert sha(ROOT/checkpoint['checkpoint'])==checkpoint['sha256']
            a=torch.load(ROOT/d['candidate'],weights_only=True,map_location='cpu');b=torch.load(ROOT/checkpoint['checkpoint'],weights_only=True,map_location='cpu')
            assert all(full_equal(a[k],b[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
        for audit in mapping['audits']:
            path=ROOT/audit['result'];assert sha(path)==audit['sha256'] and sha(ROOT/audit['checkpoint'])==audit['checkpoint_sha256']
            ev=verify_evaluation(path);assert ev['panel']==1310000000+seed*100000
            matched=sum(x['matched_steps'] for x in ev['rows']);assert matched>0
            metrics.append(dict(method='P3',seed=seed,case=ev['case'],P0_reused=False,success=ev['success'],fall=ev['fall'],goal=ev['goal_fraction'],
                work=float(np.mean([x['work'] for x in ev['rows']])),matched_work_rate=sum(x['matched_work'] for x in ev['rows'])/(.02*matched)))
            provenance[audit['result']]=audit['sha256']
        costs.append(dict(seed=seed,training_steps=r['training_steps'],new_audit_steps=sum(a['physical_steps'] for a in mapping['audits']),
            reused_admission_charge=r['reference_charge'],new_admission_steps=0,seconds=r['seconds']))
    assert len(metrics)==280
    write_csv(out/'allocation_seed_metrics.csv',metrics);write_csv(out/'experience.csv',costs)
    paired=[];allocation_summary=[]
    for case in sorted({x['case'] for x in metrics}):
        for method in ['P0','P1','P2','P3']:
            rows=[r for r in metrics if r['case']==case and r['method']==method];assert len(rows)==10
            allocation_summary.append(dict(method=method,case=case,**{k:float(np.mean([float(x[k]) for x in rows])) for k in ['success','fall','goal','matched_work_rate']}))
        for baseline in ['P0','P1','P2']:
            for metric in ['success','fall','goal','matched_work_rate']:
                left={int(x['seed']):float(x[metric]) for x in metrics if x['case']==case and x['method']=='P3'}
                right={int(x['seed']):float(x[metric]) for x in metrics if x['case']==case and x['method']==baseline}
                delta=np.array([left[s]-right[s] for s in range(200,210)]);mean=delta.mean();half=2.262157*delta.std(ddof=1)/np.sqrt(10)
                paired.append(dict(candidate='P3',baseline=baseline,case=case,metric=metric,mean=float(mean),low=float(mean-half),high=float(mean+half),n=10))
    write_csv(out/'allocation_summary.csv',allocation_summary);write_csv(out/'allocation_paired_differences.csv',paired)
    execution=read(raw/'execution.json');training=sum(x['training_steps'] for x in costs);audits=sum(x['new_audit_steps'] for x in costs)
    assert training==2621440 and execution['new_training_steps']==training and execution['new_audit_steps']==audits and execution['finite_steps']==finite_steps
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    text=['# 時刻ベースライン・有限差分・固定配分の検証','',
        'O5はA128–255の128軌跡から、生存中の各時刻の平均残り報酬を計算して固定。O群と同じ評価A/B0–127を使用し、Criticの追加学習なし。SEは固定したベースラインに条件付きであり、推定ベースライン自体の不確実性を含まない。',
        '既存3seed×3方向×3地形でh=1,0.5,0.25,0.125の中心差分を測定。各正負32軌跡、共通乱数を使用。基準のActor・正規化・Optimizer・RNGを復元し、独立した新規パネルで評価した。',
        '中心差分は有限hの推定で真の勾配の直接観測ではない。小さいhでは差分分散と接触・転倒の不連続性が影響し、偏りと非線形性を完全に同定するものではない。候補・h・地形は同一seedに依存する。',
        'P3は固定5/5/6、通常PPO、仕事コストは平地の実step比率で割る（P1と同じ規則）。128更新。P0/P1/P2の既存seed200–209と監査パネルを再利用する探索的比較。P3とP2は重要度補正の有無も異なり、純粋な適応有無の対照はP1対P3。',
        '環境数が変わるため各地形に割り当てられるreset seedの構成も変わる。P3の最初の候補がP0と一致することは要求しない。','',
        '|方式|平地成功率|3cm成功率|5cm成功率|同速度域仕事率W|','|---|---:|---:|---:|---:|']
    for method in ['P0','P1','P2','P3']:
        bycase={r['case']:r for r in allocation_summary if r['method']==method}
        text.append(f"|{method}|{bycase['flat']['success']:.1%}|{bycase['rough3']['success']:.1%}|{bycase['rough5']['success']:.1%}|{bycase['flat']['matched_work_rate']:.1f}|")
    text+=['','O5のMAE・SEはbaseline_summary.csv、全方式の予測はpredictions.csv。有限差分と評価側SEはfinite_differences.csv、独立方向微分との差はfinite_prediction_comparison.csv。近似区間は安全保証でも厳密な被覆率検定でもない。',
        f'新規主学習{training:,}step、新規最終監査{audits:,}step、有限差分評価{finite_steps:,}step。予備実行は別途pilot_results.jsonに記録。動画と生軌跡・モデルはrunsに保持。']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    proof=dict(passed=True,baseline_jobs=9,finite_jobs=27,fixed_paths=10,prediction_rows=len(predictions),
        finite_rows=len(finite),comparison_rows=len(comparison),actual_device='cuda:0',
        baseline_fit_disjoint=True,common_random_numbers_verified=True,source_states_restored=True,
        new_training_steps=training,new_audit_steps=audits,finite_steps=finite_steps,actual_total_steps=training+audits+finite_steps)
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof
