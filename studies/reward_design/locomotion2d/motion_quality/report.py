import csv,json
from pathlib import Path
import numpy as np
from .experiment import METHODS,CONDITIONS
from .metrics import quality_metrics
from studies.reward_design.locomotion2d.signal_validation.diagnostics import read
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha

PAIR_METRICS=['success','fall','raw_action_rate','clipped_action_rate','torque_rate','vertical_velocity_rms',
              'p95_substep_force_proxy','slip_distance','recurrence_holdout','cycle_hz','work']


def write(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def numeric_mean(rows,key):
    values=[float(x[key]) for x in rows if x.get(key) is not None]
    return float(np.mean(values)) if values else None


def validate_trace(data,ev):
    length=len(data['features']);assert all(np.isfinite(v).all() for v in data.values())
    assert data['q'].shape==data['torque'].shape==(length,4,8)
    assert np.allclose(data['action'],data['mean']+data['noise'],rtol=1e-6,atol=1e-6)
    issued=np.clip(data['action'],-5,5);delay=ev['delay_steps']
    applied=np.r_[np.zeros((delay,8)),issued][:length] if delay else issued
    assert np.allclose(applied,data['applied_action'],rtol=0,atol=0)
    torque=data['torque'].reshape(-1,8);cmd=data['torque_command'].reshape(-1,8)
    assert np.all(abs(torque)<=np.array(ev['effort'])+1e-9)
    if not ev['tau_seconds']:assert np.array_equal(torque,cmd)
    else:
        previous=np.zeros(8);alpha=1-np.exp(-.005/ev['tau_seconds'])
        for actual,command,before in zip(torque,cmd,data['qd_before'].reshape(-1,8)):
            expected=np.clip(previous+alpha*(command-previous),-np.array(ev['effort']),np.array(ev['effort']))
            expected[(abs(before)>np.array(ev['velocity_limit']))&(np.sign(expected)==np.sign(before))]=0.
            assert np.allclose(expected,actual,rtol=1e-10,atol=1e-10);previous=actual
    if ev['noise_scale']==0:assert np.count_nonzero(data['noise'])==0
    return quality_metrics(data)


def report(raw,out,episodes=4):
    raw=Path(raw);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    saved=[];episode_rows=[];seed_rows=[];costs=[];provenance={};steps=0
    for seed in range(200,210):
        for method in METHODS:
            folder=raw/f'{method}-seed{seed}';r=read(folder/'result.json')
            assert r['passed'] and r['source_states_restored'] and r['new_training_steps']==0 and r['actual_device']=='cuda:0'
            assert r['episodes']==episodes and len(r['evaluations'])==16 and r['cases']==['flat','rough3']
            assert r['conditions']==list(CONDITIONS) and sha(ROOT/r['source'])==r['source_sha256']
            prior=read(folder/'saved/result.json');assert prior['passed'] and len(prior['rows'])==32
            for path,digest in prior['inputs'].items():assert sha(ROOT/path)==digest
            provenance.update(prior['inputs']);saved.extend(prior['rows']);job_steps=0
            for audit in r['evaluations']:
                path=ROOT/audit['result'];assert sha(path)==audit['sha256'];ev=read(path)
                assert ev['episodes']==episodes and ev['panel']==1610000000+seed*100000
                assert ev['actual_device']=='cuda:0'
                condition=ev['condition'];assert (ev['noise_scale'],ev['delay_steps'],ev['tau_seconds'])==CONDITIONS[condition]
                case=ev['case'];local=[];actual_steps=0
                for i,row in enumerate(ev['rows']):
                    trace=path.parent/f'episode{i}.npz';assert sha(trace)==ev['traces'][trace.name]
                    with np.load(trace) as data:
                        metrics=validate_trace(data,ev);features=data['features'];length=len(features)
                        assert row['length']==length and row['fall']==bool(data['ends'][-1,0])
                        assert abs(row['work']-float(features[:,1].sum()))<1e-6
                        for key,value in metrics.items():
                            if value is not None:assert row.get(key) is not None and np.isclose(row[key],value,rtol=1e-8,atol=1e-8)
                        valid=not row['fall'] and length==500 and features[-1,8]>=5 and np.sqrt(features[:,10].mean())<=.5
                        assert bool(row['success'])==bool(valid)
                    local.append(dict(method=method,seed=seed,case=case,condition=condition,**row));actual_steps+=length
                assert actual_steps==ev['physical_steps']==audit['physical_steps'];job_steps+=actual_steps
                episode_rows.extend(local);keys={k for x in local for k in x}-{ 'method','seed','case','condition','episode'}
                aggregate=dict(method=method,seed=seed,case=case,condition=condition,episodes=episodes,
                    full_episodes=sum(x['length']==500 for x in local),steady_episodes=sum(x['steady_valid'] for x in local))
                for key in sorted(keys):aggregate[key]=numeric_mean(local,key)
                for key in PAIR_METRICS:
                    if key not in ['success','fall']:aggregate['full_only_'+key]=numeric_mean([x for x in local if x['length']==500],key)
                seed_rows.append(aggregate);provenance[audit['result']]=audit['sha256']
            assert job_steps==r['physical_steps'];steps+=job_steps
            costs.append(dict(method=method,seed=seed,new_physical_steps=job_steps,new_training_steps=0,
                reused_saved_episodes=32,inference_device='cuda:0',seconds=r['seconds']))
    assert len(saved)==1920 and len(episode_rows)==60*16*episodes and len(seed_rows)==960
    write(out/'saved_episode_metrics.csv',saved);write(out/'episode_metrics.csv',episode_rows);write(out/'seed_metrics.csv',seed_rows);write(out/'experience.csv',costs)
    summary=[];valid_counts=[]
    for method in METHODS:
        for case in ['flat','rough3']:
            for condition in CONDITIONS:
                selected=[x for x in seed_rows if x['method']==method and x['case']==case and x['condition']==condition];assert len(selected)==10
                row=dict(method=method,case=case,condition=condition,seeds=10)
                keys=sorted({key for item in selected for key in item})
                for key in keys:
                    if key not in ['method','seed','case','condition']:
                        row[key]=numeric_mean(selected,key)
                        valid_counts.append(dict(method=method,case=case,condition=condition,metric=key,
                            valid_seeds=sum(item.get(key) is not None for item in selected),total_seeds=10))
                summary.append(row)
    write(out/'summary.csv',summary);write(out/'valid_seed_counts.csv',valid_counts);paired=[]
    for method in METHODS:
        for case in ['flat','rough3']:
            for condition in list(CONDITIONS)[1:]:
                baseline='noise100' if condition.startswith('noise') else 'noise0'
                for metric in PAIR_METRICS:
                    left={x['seed']:x.get(metric) for x in seed_rows if x['method']==method and x['case']==case and x['condition']==condition}
                    right={x['seed']:x.get(metric) for x in seed_rows if x['method']==method and x['case']==case and x['condition']==baseline}
                    delta=[left[s]-right[s] for s in range(200,210) if left[s] is not None and right[s] is not None]
                    n=len(delta);mean=float(np.mean(delta)) if n else None
                    # Use only full10seed comparisons for t95; missing metric cases remain descriptive.
                    half=float(2.262157*np.std(delta,ddof=1)/np.sqrt(10)) if n==10 else None
                    paired.append(dict(method=method,case=case,condition=condition,baseline=baseline,metric=metric,n=n,mean=mean,
                        low=mean-half if half is not None else None,high=mean+half if half is not None else None,interval='unadjusted paired t95 only if all10 seeds'))
    write(out/'paired_differences.csv',paired)
    execution=read(raw/'execution.json');assert execution['jobs']==60 and execution['physical_steps']==steps and execution['new_training_steps']==0
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    lines=['# A2歩行品質：保存軌跡・ノイズ・接地・動特性の診断','',
        '既存seed200–209のH0・P0–P4を使用。再学習は0。Aは既存平地・3cm各16軌跡の解析（1920軌跡）。B/C/Dは新規独立パネル1610000000+seed×100000を使い、各条件の初期状態・時刻別Gaussian乱数を共通化した。',
        f'各方式・seed・地形・条件で{episodes}エピソード。B/Cはノイズ倍率1/0.5/0.25/0。Dは決定論的方策に指令遅延20/40ms、またはモータトルク一次遅れ20/50msを適用。Dの基準はnoise0。実機の同定済み値ではなく診断用の仮定である。',
        '物理substepは5ms。モータのPD指令から受動減衰を分離し、一次遅れを正確な指数離散化で適用。元のトルクを打ち消して実トルクを加える。effort制限と速度超過方向の抑制を維持する。遅延キューと実トルクは0初期化。観測の前回行動は実際に適用された指令であり、遅延キューは観測に追加しない。',
        '滑らかさの評価は初期2秒を除く。行動の平均・ノイズ・交差成分を分解し、トルク・角速度・接触を200Hzで記録。関節jerkは有限差分のproxyで接触衝撃に敏感。仕事・トルクは消費電力と同一ではない。',
        '周期性は前進位置を除いた21次元状態に固定の物理スケールを使用する。0.2–1.0秒の候補周期を定常区間前半で選び、後半の再帰誤差を報告。周期の存在や力学的な漸近安定性を証明する指標ではない。',
        'Aの保存特徴には胴体高さ・上下速度がなく、pitch・前後速度の変動を解析した。胴体上下動はB/Cで新規計測する。',
        '転倒したエピソードの未観測部分を補完しない。指標は観測された定常区間に条件付きで、定常区間が短い場合は欠測。成功率・転倒率・有効エピソード数と併読し、10秒完走限定のfull_only指標も併記する。','',
        '|方式|平地成功率 noise1|平地成功率 noise0|行動変化率 noise1|行動変化率 noise0|上下速度RMS noise1|上下速度RMS noise0|',
        '|---|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return 'NA' if x is None else f'{x:.3g}'
    for method in METHODS:
        a=next(x for x in summary if x['method']==method and x['case']=='flat' and x['condition']=='noise100')
        b=next(x for x in summary if x['method']==method and x['case']=='flat' and x['condition']=='noise0')
        lines.append(f"|{method}|{a['success']:.1%}|{b['success']:.1%}|{fmt(a.get('raw_action_rate'))}|{fmt(b.get('raw_action_rate'))}|{fmt(a.get('vertical_velocity_rms'))}|{fmt(b.get('vertical_velocity_rms'))}|")
    lines+=['','全条件はsummary.csv、seed単位はseed_metrics.csv、未補正の対応区間はpaired_differences.csv。多数の探索的指標であり、有意性を安全保証や一般的優位性に読み替えない。脚間位相や歩幅を報酬に追加していない。',
        f'本実験の新規物理実行{steps:,}step、学習更新0。予備試行と受動計測の再現検証の実費はpilot_results.jsonに別記。既存研究・動画は変更していない。E/Fの動特性付き学習・混合コスト学習は未実施。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    proof=dict(passed=True,jobs=60,episodes_per_condition=episodes,conditions=8,terrains=2,saved_episodes=1920,
        new_episodes=len(episode_rows),seed_rows=960,actual_device='cuda:0',source_states_restored=True,
        trace_metrics_recomputed=True,delay_and_torque_lag_verified=True,new_training_steps=0,physical_steps=steps)
    (out/'verification.json').write_text(json.dumps(proof,indent=2));return proof
