import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.multiterrain_ablation.analyze import write_csv
from .estimators import *


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def report(raw,out):
    raw=Path(raw);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    replays=list(csv.DictReader((ROOT/'studies/reward_design/locomotion2d/gradient_crossfit/results/replay_checks.csv').open()))
    predictions=[];similarity=[];critics=[];provenance={};jobs=[]
    for seed in [100,103,106]:
        historical=read(ROOT/'runs/locomotion2d-multiterrain-ablation/main/gradient'/f'seed{seed}/result.json')
        for case in ['flat','rough1','rough3']:
            folder=raw/f'seed{seed}-{case}';r=read(folder/'result.json')
            assert r['passed'] and r['episodes']==128 and r['source_actor_optimizer_RNG_unchanged']
            assert r['new_physical_steps']==0 and r['new_actor_updates']==0
            assert r['fit']['actual_parameter_delta']>0 and r['fit']['updates']>0 and not r['fit']['B_used_for_fit']
            assert r['max_O2_O3_weight_error']<1e-5 and r['directional_finite_difference_relative_error']<.08
            assert sha(ROOT/r['critic'])==r['critic_sha256']
            for path,digest in r['inputs'].items():assert sha(ROOT/path)==digest
            provenance.update(r['inputs']);jobs.append(r)
            panels=[]
            for record in r['panels']:
                path=ROOT/record['path'];assert sha(path)==record['sha256']
                with np.load(path) as a:panel={k:a[k] for k in a.files}
                assert panel['scores'].shape[0]==128 and panel['weighted'].shape[:3]==(128,4,3)
                assert np.array_equal(panel['weighted'][:,1],panel['weighted'][:,2])
                assert all(np.isfinite(v).all() for v in panel.values());panels.append(panel)
            critics.append(dict(seed=seed,case=case,updates=r['fit']['updates'],parameter_delta=r['fit']['actual_parameter_delta'],
                **{f'{name}_{metric}':r['fit'][name][m] for name in ['fit_rmse','validation_rmse'] for m,metric in enumerate(METRICS)}))
            direction_data={}
            for damping in [.01,.1,1.]:
                replay=next(x for x in replays if int(x['seed'])==seed and float(x['damping'])==damping)
                path=ROOT/replay['update'];assert sha(path)==replay['sha256'];provenance[replay['update']]=sha(path)
                with np.load(path) as a:u=a['delta']
                direction_data[damping]=(u,panels[1]['scores']@u,np.einsum('eimd,d->eim',panels[1]['weighted'],u))
            for n in SIZES:
                for method in METHODS:
                    for m,metric in enumerate(METRICS):
                        gradients=[estimate(p['scores'],p['weighted'],p['totals'],method,n,m) for p in panels]
                        denominator=np.linalg.norm(gradients[0])*np.linalg.norm(gradients[1])
                        cos=float(gradients[0]@gradients[1]/denominator) if denominator>1e-12 else None
                        similarity.append(dict(seed=seed,case=case,n=n,method=method,metric=metric,cosine=cos,
                            normA=float(np.linalg.norm(gradients[0])),normB=float(np.linalg.norm(gradients[1]))))
                        for damping in [.01,.1,1.]:
                            u,score_projection,weighted_projection=direction_data[damping]
                            a_prediction=float(gradients[0]@u);b_prediction=float(gradients[1]@u)
                            old=next(x for x in historical['predictions'] if x['damping']==damping and x['case']==case and x['metric']==metric)
                            if method=='O0' and n==16:assert abs(a_prediction-old['predicted'])<=.02+2e-4*abs(old['predicted'])
                            b=panels[1]
                            se=directional_se(score_projection,weighted_projection,b['totals'],method,n,m)
                            predictions.append(dict(seed=seed,case=case,n=n,method=method,metric=metric,damping=damping,
                                A_prediction=a_prediction,B_prediction=b_prediction,observed=old['observed'],SE=se,
                                low=b_prediction-1.96*se,high=b_prediction+1.96*se,
                                abs_B_error=abs(b_prediction-old['observed']),variance_estimate=se*se,
                                variance_times_n=se*se*n,critic_pool_episodes=128 if method in ['O2','O3','O4'] else 0,
                                direction_validation_episode_equivalents=16+n+(128 if method in ['O2','O3','O4'] else 0)))
    assert len(jobs)==9 and len(predictions)==1215 and len(similarity)==405
    write_csv(out/'predictions.csv',predictions);write_csv(out/'gradient_similarity.csv',similarity);write_csv(out/'critic_fit.csv',critics)
    summary=[]
    for case in ['flat','rough1','rough3']:
        for n in SIZES:
            for metric in METRICS:
                for method in METHODS:
                    selected=[r for r in predictions if r['case']==case and r['n']==n and r['metric']==metric and r['method']==method]
                    assert len(selected)==9
                    summary.append(dict(case=case,n=n,metric=metric,method=method,seed_count=3,candidate_count=9,
                        mean_absolute_error=float(np.mean([r['abs_B_error'] for r in selected])),
                        mean_SE=float(np.mean([r['SE'] for r in selected])),
                        mean_variance_times_n=float(np.mean([r['variance_times_n'] for r in selected]))))
    write_csv(out/'summary.csv',summary)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    execution=read(raw/'execution.json')
    text=['# 凍結方策上の勾配推定法O0–O4比較','',
        '既存3seed・3地形・同じ保存軌跡を使用。新規物理実行とActor更新は0。CriticだけをCUDAで学習した。',
        'Critic用はA128–255の128軌跡（96fit/32validation）。評価A0–127、独立B0–127はCritic学習に使わない。16/64/128は入れ子prefix。',
        '全方式γ=1、完全有限軌跡、終端bootstrap=0。目的は総tracking/10、転倒は最終失敗指標、仕事は総絶対機械仕事J。エピソードあたりで平均し、Advantage正規化をしない。',
        'O0=全軌跡MC+LOO、O1=RTG、O2=RTG−V、O3=GAEλ1、O4=GAEλ0.95。O2/O3は代数的に同じで、重みの恒等式を検証した後に同じ勾配を使用する。',
        '既存9方向を固定してBの方向微分を予測し、既存の独立実測変化との差を測定。O0のSEはLOO依存性を反映したdelete-oneジャックナイフ、他はエピソード寄与の標本SE。',
        '±1.96SEは近似区間であり安全保証ではない。未観測の転倒でSEが0でも安全性を意味しない。O4には価値誤差とλ<1による偏りがあり得る。',
        '分散推定と実測予測誤差は異なる。経験費用にはCritic用128軌跡の既存データ利用も含め、実際の新規NN更新数・時間と分離した。','',
        '|地形|指標|n|方式|独立予測の平均絶対誤差|平均SE|','|---|---|---:|---|---:|---:|']
    for row in summary:
        if row['n']==128:
            text.append(f"|{row['case']}|{row['metric']}|128|{row['method']}|{row['mean_absolute_error']:.5g}|{row['mean_SE']:.5g}|")
    text+=['','同一seedの地形・候補・prefixは独立反復ではない。9候補を独立9seedとして推論しない。各値は固定歴史的方向に対する条件付き診断で、新しい更新方式の学習性能を検証していない。',
           f"実測所要時間（集計前）{execution['seconds']:.1f}秒。独立勾配のcosだけでなく、予測精度とSE、Criticの独立validation RMSEを併せて解釈する。"]
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    proof=dict(passed=True,jobs=9,prediction_rows=len(predictions),similarity_rows=len(similarity),
        critic_updates=sum(r['fit']['updates'] for r in jobs),all_critic_actual_device='cuda:0',
        O2_O3_identity_verified=True,O0_historical_prediction_verified=True,source_actor_optimizer_RNG_unchanged=True,
        B_used_for_critic=False,new_physical_steps=0,new_actor_updates=0,raw_inputs_sha256_verified=True)
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof
