import csv,json
from pathlib import Path
import numpy as np
import torch
from .experiment import HS,SIZES,weight_diagnostics
from studies.reward_design.locomotion2d.signal_validation.diagnostics import read,METRICS
from studies.reward_design.locomotion2d.gradient_estimators.estimators import directional_se
from studies.reward_design.locomotion2d.multiterrain_ablation.analyze import write_csv
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.n_confirmation.analyze import verify_evaluation
from studies.reward_design.locomotion2d.protected_directions.learner import full_equal


def table(path):return list(csv.DictReader(Path(path).open(encoding='utf-8')))


def loo(values,scores):
    n=len(values);return float(((values-(values.sum()-values)/(n-1))*scores).mean())


def report(raw,out):
    raw=Path(raw);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    prior=ROOT/'studies/reward_design/locomotion2d/signal_validation/results'
    finite=table(prior/'finite_differences.csv');old_predictions=table(prior/'predictions.csv')
    ratios=[];predictions=[];equal=[];provenance={};offline_costs=[]
    for path in [prior/'finite_differences.csv',prior/'predictions.csv',prior/'allocation_seed_metrics.csv']:
        provenance[str(path.relative_to(ROOT))]=sha(path)
    for seed in [100,103,106]:
        for case in ['flat','rough1','rough3']:
            folder=raw/'offline'/f'seed{seed}-{case}';r=read(folder/'result.json')
            assert r['passed'] and r['episodes']==256 and r['actual_device']=='cuda:0'
            assert r['source_states_restored'] and r['new_physical_steps']==r['new_training_steps']==0
            assert r['baseline_fit_indices']==list(range(128,256)) and r['baseline_panel']==0 and r['IS_evaluation_panel']==1
            assert r['ordinary_unclipped_IS'] and r['small_h_relative_score_error']<.08
            assert sha(folder/'samples.npz')==r['samples_sha256']
            offline_costs.append(dict(seed=seed,case=case,reused_C_episodes=128,reused_B_episodes=256,
                same_budget_C_plus_B128=256,IS_raw_evaluation_episodes=256,IS_centered_total_usage=384,
                new_physical_steps=0,new_NN_updates=0,seconds=r['seconds'],actual_device=r['actual_device']))
            for path,digest in r['input_hashes'].items():assert sha(ROOT/path)==digest
            provenance.update(r['input_hashes'])
            with np.load(folder/'samples.npz') as data:s={k:data[k] for k in data.files}
            assert s['logratios'].shape==(256,3,4,2) and np.allclose(np.exp(s['logratios']),s['weights'])
            assert np.allclose(s['fixed_baseline'],s['Ctotals'].mean(0))
            assert np.allclose(s['direct_score'],s['Bprojection'][:16],rtol=.001,atol=.0002)
            for d,record in enumerate(r['directions']):
                damping=float(record['damping']);assert sha(ROOT/record['update'])==record['sha256']
                for j,h in enumerate(HS):
                    for n in SIZES:
                        for k,sign in enumerate([-1,1]):
                            diag=weight_diagnostics(s['logratios'][:n,d,j,k])
                            ratios.append(dict(seed=seed,case=case,damping=damping,h=h,n=n,sign=sign,**diag))
                        coefficient=(s['weights'][:n,d,j,1]-s['weights'][:n,d,j,0])/(2*h)
                        for m,metric in enumerate(METRICS):
                            ref=next(x for x in finite if int(x['seed'])==seed and x['case']==case and float(x['damping'])==damping and float(x['h'])==h and x['metric']==metric)
                            for method,baseline in [('IS_raw',0.),('IS_fixed_baseline',s['fixed_baseline'][m])]:
                                values=coefficient*(s['totals'][:n,m]-baseline)
                                value=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(n))
                                reference=float(ref['derivative']);finite_se=float(ref['SE']);combined=float(np.hypot(se,finite_se))
                                predictions.append(dict(seed=seed,case=case,damping=damping,h=h,n=n,metric=metric,method=method,
                                    prediction=value,SE=se,central_derivative=reference,finite_SE=finite_se,
                                    combined_SE=combined,abs_error=abs(value-reference),
                                    within_approx_combined_interval=bool(abs(value-reference)<=1.96*combined),
                                    fit_episodes=128 if method=='IS_fixed_baseline' else 0,
                                    evaluation_episodes=n,total_episode_usage=n+(128 if method=='IS_fixed_baseline' else 0)))
                for m,metric in enumerate(METRICS):
                    reference=next(x for x in old_predictions if int(x['seed'])==seed and x['case']==case and float(x['damping'])==damping
                        and x['metric']==metric and x['method']=='O5' and int(x['n'])==128)
                    observed=float(reference['observed']);pool_y=np.r_[s['Ctotals'][:,m],s['totals'][:128,m]]
                    pool_z=np.r_[s['Cprojection'][:,d],s['Bprojection'][:128,d]]
                    for method,y,z in [('O0_same_pool_256',pool_y,pool_z),('O0_B128',s['totals'][:128,m],s['Bprojection'][:128,d])]:
                        value=loo(y,z);n=len(y);se=directional_se(z,None,y[:,None],'O0',n,0)
                        equal.append(dict(seed=seed,case=case,damping=damping,metric=metric,method=method,
                            prediction=value,SE=se,observed=observed,abs_error=abs(value-observed),fit_episodes=0,
                            evaluation_episodes=n,total_episode_usage=n))
                    equal.append(dict(seed=seed,case=case,damping=damping,metric=metric,method='O5_fit128_B128',
                        prediction=float(reference['B_prediction']),SE=float(reference['SE']),observed=observed,
                        abs_error=float(reference['abs_B_error']),fit_episodes=128,evaluation_episodes=128,total_episode_usage=256))
    assert len(ratios)==864 and len(predictions)==2592 and len(equal)==243
    write_csv(out/'importance_diagnostics.csv',ratios);write_csv(out/'likelihood_predictions.csv',predictions)
    write_csv(out/'equal_budget_predictions.csv',equal)
    write_csv(out/'offline_experience.csv',offline_costs)
    equal_summary=[];is_summary=[]
    for case in ['flat','rough1','rough3']:
        for metric in METRICS:
            for method in ['O0_same_pool_256','O0_B128','O5_fit128_B128']:
                rows=[x for x in equal if x['case']==case and x['metric']==metric and x['method']==method];assert len(rows)==9
                equal_summary.append(dict(case=case,metric=metric,method=method,MAE=float(np.mean([x['abs_error'] for x in rows])),mean_SE=float(np.mean([x['SE'] for x in rows]))))
            for h in HS:
                for method in ['IS_raw','IS_fixed_baseline']:
                    rows=[x for x in predictions if x['case']==case and x['metric']==metric and x['method']==method and x['h']==h and x['n']==256]
                    assert len(rows)==9
                    is_summary.append(dict(case=case,metric=metric,h=h,method=method,MAE=float(np.mean([x['abs_error'] for x in rows])),
                        mean_SE=float(np.mean([x['SE'] for x in rows])),mean_finite_SE=float(np.mean([x['finite_SE'] for x in rows]))))
    write_csv(out/'equal_budget_summary.csv',equal_summary);write_csv(out/'likelihood_summary.csv',is_summary)
    metrics=table(prior/'allocation_seed_metrics.csv');costs=[];allocations=[]
    mu=np.array([6,5,5])/16.;q=np.array([5,5,6])/16.;w=mu/q;ess=2048/float(np.sum(q*w*w))
    for seed in range(200,210):
        folder=raw/'fixed'/'paths'/f'P4-seed{seed}';r=read(folder/'result.json');mapping=read(folder/'audit_map.json')
        assert r['method']=='P4' and r['actual_device']=='cuda:0' and r['ppo_update_calls']==128 and r['training_steps']==262144
        assert len(r['allocations'])==8 and len(r['diagnostics'])==128 and len(mapping['audits'])==7
        assert r['budget_endpoint']['update']==128
        for diag in r['diagnostics']:
            assert diag['actor_delta_norm']>0 and abs(diag['importance_ess']-ess)<.003 and abs(diag['weighted_mass']-1)<1e-5
        initial=torch.load(folder/'step0.pt',weights_only=True,map_location='cpu');source=ROOT/r['startup']['source']
        assert sha(source)==r['startup']['source_sha256'];original=torch.load(source,weights_only=True,map_location='cpu')
        assert all(full_equal(initial[k],original[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
        for allocation in r['allocations']:
            assert allocation['counts']==allocation['next_counts']==[5,5,6]
            assert np.allclose(allocation['importance'],w) and np.allclose(allocation['actual_step_q'],q)
            assert allocation['case_steps']==[10240,10240,12288] and abs(allocation['weighted_step_mass']-1)<1e-12
            assert abs(allocation['effective_flat_penalty']-r['startup']['coefficient'])<1e-12
            allocations.append(dict(seed=seed,block=allocation['block'],ESS=ess,**{f'weight_{i}':float(w[i]) for i in range(3)}))
        for decision,checkpoint in zip(r['decisions'],r['ledger'][1:]):
            assert decision['accepted'] and decision['actor_delta_norm']>0
            assert sha(ROOT/decision['candidate'])==decision['candidate_sha256'] and sha(ROOT/checkpoint['checkpoint'])==checkpoint['sha256']
            a=torch.load(ROOT/decision['candidate'],weights_only=True,map_location='cpu');b=torch.load(ROOT/checkpoint['checkpoint'],weights_only=True,map_location='cpu')
            assert all(full_equal(a[k],b[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
        for audit in mapping['audits']:
            path=ROOT/audit['result'];assert sha(path)==audit['sha256'] and sha(ROOT/audit['checkpoint'])==audit['checkpoint_sha256']
            ev=verify_evaluation(path);assert ev['panel']==1310000000+seed*100000
            matched=sum(x['matched_steps'] for x in ev['rows']);assert matched>0
            metrics.append(dict(method='P4',seed=seed,case=ev['case'],P0_reused=False,success=ev['success'],fall=ev['fall'],goal=ev['goal_fraction'],
                work=float(np.mean([x['work'] for x in ev['rows']])),matched_work_rate=sum(x['matched_work'] for x in ev['rows'])/(.02*matched)))
            provenance[audit['result']]=audit['sha256']
        costs.append(dict(seed=seed,new_training_steps=r['training_steps'],new_audit_steps=sum(x['physical_steps'] for x in mapping['audits']),
            reused_admission_charge=r['reference_charge'],new_offline_physical_steps=0))
    assert len(metrics)==350 and len(allocations)==80
    write_csv(out/'allocation_seed_metrics.csv',metrics);write_csv(out/'allocations.csv',allocations);write_csv(out/'experience.csv',costs)
    paired=[];summary=[]
    for case in sorted({x['case'] for x in metrics}):
        for method in ['P0','P1','P2','P3','P4']:
            rows=[x for x in metrics if x['case']==case and x['method']==method];assert len(rows)==10
            summary.append(dict(method=method,case=case,**{k:float(np.mean([float(x[k]) for x in rows])) for k in ['success','fall','goal','matched_work_rate']}))
        for baseline in ['P0','P1','P2','P3']:
            for metric in ['success','fall','goal','matched_work_rate']:
                left={int(x['seed']):float(x[metric]) for x in metrics if x['case']==case and x['method']=='P4'}
                right={int(x['seed']):float(x[metric]) for x in metrics if x['case']==case and x['method']==baseline}
                delta=np.array([left[s]-right[s] for s in range(200,210)]);mean=delta.mean();half=2.262157*delta.std(ddof=1)/np.sqrt(10)
                paired.append(dict(candidate='P4',baseline=baseline,case=case,metric=metric,mean=float(mean),low=float(mean-half),high=float(mean+half),n=10))
    write_csv(out/'allocation_summary.csv',summary);write_csv(out/'allocation_paired_differences.csv',paired)
    training=sum(x['new_training_steps'] for x in costs);audits=sum(x['new_audit_steps'] for x in costs)
    execution=read(raw/'execution.json');assert execution['new_training_steps']==training==2621440 and execution['new_audit_steps']==audits and execution['new_offline_physical_steps']==0
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    text=['# 尤度比による有限更新予測・経験数一致・固定配分補正','',
        '既存seed100/103/106の凍結方策と9方向を再利用。新規物理実行なしでB256軌跡上の正負4段階の尤度比を計算した。元のfloat32方策の平均・分散を使い、Gaussian対数尤度と軌跡和をfloat64で計算。Actor以外の正規化・環境を変更しない。',
        '普通の非クリップISと、独立C=A128–255から固定した総報酬ベースライン付きISを併記。自己正規化しない。ESS・最大正規化重み・log重み・重み平均を全候補で記録。有限標本の重み退化は、安全性や予測精度を保証しない。',
        'h=0.001で対数尤度比の微分とスコア内積を照合。有限h予測は既存の独立32組の中心差分と比較する。中心差分側SEとIS側SEを分けて示す。共通方向・h・地形は独立反復ではない。',
        '総経験数一致では同じC128+B128を使用。O5はC128で時刻ベースラインを推定しB128で予測。O0はC128+B128の全256軌跡でMC+LOOを推定する。O0_B128は費用を揃えない従来対照として併記。既存方向の生成用A0–15は共通費用で、今回の256軌跡には入らない。',
        'P4は固定5/5/6、μ=(6,5,5)/16、実step比qに対するμ/qでActor・Critic・entropy・Advantage統計・観測統計を補正。仕事コストの固定基準もP2と同じ。有限PPO全体やエピソード目的の厳密な同値性を主張しない。既存seed200–209の再利用による探索的比較。','',
        '|方式|平地成功率|3cm成功率|5cm成功率|同速度域仕事率W|','|---|---:|---:|---:|---:|']
    for method in ['P0','P1','P2','P3','P4']:
        c={x['case']:x for x in summary if x['method']==method}
        text.append(f"|{method}|{c['flat']['success']:.1%}|{c['rough3']['success']:.1%}|{c['rough5']['success']:.1%}|{c['flat']['matched_work_rate']:.1f}|")
    text+=['','推定精度はequal_budget_summary.csvとlikelihood_summary.csv。全候補の重要度診断はimportance_diagnostics.csv。方式間の未補正95%対応t区間はallocation_paired_differences.csv。',
        f'本実験の新規主学習{training:,}step、最終監査{audits:,}step、尤度比・総経験数一致診断の新規物理実行0。予備試行の実費はpilot_results.jsonに別記。']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    proof=dict(passed=True,offline_jobs=9,fixed_paths=10,IS_prediction_rows=len(predictions),importance_rows=len(ratios),
        equal_budget_rows=len(equal),actual_device='cuda:0',same_256_episode_pool_verified=True,
        ordinary_unclipped_IS_verified=True,source_states_restored=True,all_P4_weights_and_updates_verified=True,
        new_training_steps=training,new_audit_steps=audits,new_offline_physical_steps=0,actual_total_steps=training+audits)
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof
