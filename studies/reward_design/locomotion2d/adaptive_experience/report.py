import csv,json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.n_confirmation.analyze import verify_evaluation
from studies.reward_design.locomotion2d.multiterrain_ablation.analyze import write_csv
from studies.reward_design.locomotion2d.protected_directions.learner import full_equal
from .sampling import allocate,MU,CASES


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def report(raw,out):
    raw=Path(raw);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    oldraw=ROOT/'runs/locomotion2d-n-confirmation/main'
    metrics=[];costs=[];allocations=[];diagnostics=[];provenance={};steps=0;audit_steps=0;paths=0
    for seed in range(200,210):
        source=read(oldraw/'sources'/f'seed{seed}'/'result.json');assert source['qualified']
        for method in ['P0','P1','P2']:
            reused=method=='P0'
            folder=(oldraw/'paths'/f'N1-seed{seed}') if reused else raw/'paths'/f'{method}-seed{seed}'
            r=read(folder/'result.json');provenance[str((folder/'result.json').relative_to(ROOT))]=sha(folder/'result.json')
            assert r['actual_device']=='cuda:0' and r['training_steps']==262144 and r['ppo_update_calls']==128
            assert len(r['decisions'])==8 and r['selection_steps']==0 and r['budget_endpoint']['update']==128
            assert r['startup']['source_sha256']==source['checkpoint_sha256']==sha(ROOT/source['checkpoint'])
            original=torch.load(ROOT/source['checkpoint'],weights_only=True,map_location='cpu')
            initial=torch.load(folder/'step0.pt',weights_only=True,map_location='cpu')
            fields=['policy','optimizer','torch_rng','cuda_rng'];assert all(full_equal(original[k],initial[k]) for k in fields)
            baseline=torch.load(oldraw/'paths'/f'N1-seed{seed}'/'candidate16.pt',weights_only=True,map_location='cpu')
            candidate1=torch.load(folder/'candidate16.pt',weights_only=True,map_location='cpu')
            assert all(full_equal(candidate1[k],baseline[k]) for k in fields)
            for decision,record in zip(r['decisions'],r['ledger'][1:]):
                assert decision['accepted'] and decision['actor_delta_norm']>0
                candidate=ROOT/decision['candidate'];retained=ROOT/record['checkpoint']
                assert sha(candidate)==decision['candidate_sha256'] and sha(retained)==record['sha256']
                a=torch.load(candidate,weights_only=True,map_location='cpu');b=torch.load(retained,weights_only=True,map_location='cpu')
                assert all(full_equal(a[k],b[k]) for k in fields)
                assert record['training_steps']==decision['block']*32768
                assert record['total_steps']==record['training_steps']+source['admission']['physical_steps']
            if not reused:
                paths+=1;steps+=r['training_steps'];expected=np.array([6,5,5]);assert len(r['allocations'])==8
                for a in r['allocations']:
                    counts=np.array(a['counts']);assert np.array_equal(counts,expected)
                    q=counts/16.;assert np.array_equal(np.array(a['case_steps']),counts*2048)
                    assert np.all(counts>=3) and counts.sum()==16
                    assert np.allclose(a['actual_step_q'],q)
                    totals=np.array(a['completed_episodes']);successes=np.array(a['successful_episodes'])
                    assert np.all(totals>=successes) and np.all(successes>=0)
                    next_counts,p,desired=allocate(successes,totals)
                    assert np.array_equal(next_counts,a['next_counts']) and np.allclose(p,a['smoothed_success'])
                    assert np.allclose(desired,a['desired_next_q'])
                    assert np.allclose(a['empirical_episode_q'],totals/max(1,totals.sum()))
                    expected=next_counts
                    w=MU/q if method=='P2' else np.ones(3)
                    assert np.allclose(a['importance'],w) and abs(q@w-1)<1e-12
                    assert abs(a['flat_penalty']*q[0]*w[0]-r['startup']['coefficient'])<1e-12
                    ess=2048/(q@(w*w))
                    for d in [d for d in r['diagnostics'] if d['block']==a['block']]:
                        assert d['actor_delta_norm']>0 and abs(d['importance_ess']-ess)<.002 and abs(d['weighted_mass']-1)<1e-5
                        diagnostics.append(dict(seed=seed,method=method,**d))
                    for i,case in enumerate(CASES):
                        allocations.append(dict(seed=seed,method=method,block=a['block'],case=case,count=int(counts[i]),
                            step_q=float(q[i]),steps=a['case_steps'][i],episodes=int(totals[i]),successes=int(successes[i]),
                            episode_q=a['empirical_episode_q'][i],success_probability=float(p[i]),importance=float(w[i]),
                            next_count=int(next_counts[i]),flat_penalty=a['flat_penalty'],importance_ess=ess))
            mapping=read(folder/'audit_map.json');assert len(mapping['audits'])==7
            for audit in mapping['audits']:
                path=ROOT/audit['result'];assert sha(path)==audit['sha256']
                ev=verify_evaluation(path);assert ev['panel']==1310000000+seed*100000
                assert sha(ROOT/audit['checkpoint'])==audit['checkpoint_sha256']
                provenance[str(path.relative_to(ROOT))]=sha(path)
                if not reused:audit_steps+=ev['physical_steps']
                matched=sum(row['matched_steps'] for row in ev['rows']);assert matched>0
                metrics.append(dict(method=method,seed=seed,case=ev['case'],P0_reused=reused,
                    success=ev['success'],fall=ev['fall'],goal=ev['goal_fraction'],
                    work=float(np.mean([row['work'] for row in ev['rows']])),
                    matched_work_rate=sum(row['matched_work'] for row in ev['rows'])/(.02*matched)))
            costs.append(dict(method=method,seed=seed,P0_reused=reused,standalone_training_steps=r['training_steps'],
                admission_charge=r['reference_charge'],standalone_suffix_total=r['total_charged_steps'],
                new_training_steps=0 if reused else r['training_steps'],new_audit_steps=0 if reused else sum(a['physical_steps'] for a in mapping['audits']),
                reused_source_acquisition_steps=source['source_total_physical_steps']))
    assert paths==20 and len(metrics)==210 and len(allocations)==480
    execution=read(raw/'execution.json');assert steps==5242880==execution['training_steps']
    assert audit_steps==execution['audit_steps'] and execution['actual_total_steps']==steps+audit_steps
    differences=[];summary=[]
    for case in ['flat','rough1','rough2','rough3','rough5','forward09','backward09']:
        for method in ['P0','P1','P2']:
            selected=[r for r in metrics if r['method']==method and r['case']==case];assert len(selected)==10
            summary.append(dict(method=method,case=case,**{k:float(np.mean([r[k] for r in selected])) for k in ['success','fall','goal','work','matched_work_rate']}))
        for left,right in [('P1','P0'),('P2','P0'),('P2','P1')]:
            for metric in ['success','fall','goal','matched_work_rate']:
                a={r['seed']:r[metric] for r in metrics if r['method']==left and r['case']==case}
                b={r['seed']:r[metric] for r in metrics if r['method']==right and r['case']==case}
                delta=np.array([a[s]-b[s] for s in sorted(a)]);half=2.2621571628540993*delta.std(ddof=1)/np.sqrt(10)
                differences.append(dict(candidate=left,baseline=right,case=case,metric=metric,mean=float(delta.mean()),
                    low=float(delta.mean()-half),high=float(delta.mean()+half),n=10,interval='unadjusted paired t95%'))
    for name,data in [('seed_metrics',metrics),('summary',summary),('paired_differences',differences),('experience',costs),('allocations',allocations),('diagnostics',diagnostics)]:
        write_csv(out/f'{name}.csv',data)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    text=['# 適応的な経験配分 P0–P2','',
        '既存seed200–209の共通H0を再利用。P0は既存N1の固定6/5/5結果を生軌跡・checkpointと照合して再利用し、P1/P2の20経路を新規学習した。新しい独立seed確認ではない。',
        '全方式128 PPO更新・262,144主学習step。入場評価込み320,000step以内で全方式が最終checkpointに到達した。最終監査費用は別途明示。',
        '適応は直前ブロックの完了エピソードのBeta(1,1)平滑成功率pとp(1−p)から決定。固定基準μ=(6,5,5)/16を半分残し、各地形最低3環境で整数配分した。追加の判定評価は使わない。',
        'P1は適応混合で通常PPO。平地仕事係数を実際のq_flatで割り、仕事目的の相対量が配分だけで変わらないようにした。',
        'P2はμ/qでActor・Critic・entropy・Advantage正規化・観測統計を補正。qは16環境×128stepの実際のstep比率。エピソード比率は別に記録し、エピソードreturn目的を厳密に補正したとは主張しない。',
        '固定混合のPPO代理項を対象とする補正であり、GAE、クリッピング、Adam、共有関数近似を含む有限学習全体が等価になる保証はない。','',
        '|方式|平地成功率|3cm成功率|5cm成功率|同速度域仕事率W|','|---|---:|---:|---:|---:|']
    for method in ['P0','P1','P2']:
        cases={r['case']:r for r in summary if r['method']==method}
        text.append(f"|{method}|{cases['flat']['success']:.1%}|{cases['rough3']['success']:.1%}|{cases['rough5']['success']:.1%}|{cases['flat']['matched_work_rate']:.1f}|")
    text+=['','各blockの環境・step・episode頻度、成功率、重要度、ESSはallocations.csv。対応区間はpaired_differences.csv。未知環境への保証、最適な配分の証明、電力効率の改善を主張しない。']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    proof=dict(passed=True,new_paths=20,reused_P0_paths=10,allocations_case_rows=480,new_training_steps=steps,
        new_audit_steps=audit_steps,actual_total_steps=steps+audit_steps,actual_device='cuda:0',
        first_candidates_match_fixed_baseline=True,importance_actual_step_frequency_verified=True,
        episode_frequency_reported_separately=True,source_states_and_raw_audits_verified=True,
        caveat='P2 corrects fixed collected-step mixture surrogate; not a proof of fixed episodic objective or nonlinear PPO equivalence')
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof
