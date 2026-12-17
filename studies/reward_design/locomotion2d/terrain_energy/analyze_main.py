"""Seed-level terrain/work comparison, including failed policies and audit costs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .run_experiment import HERE, ROOT, sha

METRICS = ['success','fall','survival_seconds','distance','body_rmse','world_rmse','goal_fraction',
           'torque_square','work','corr_front_lr','corr_rear_lr','cycle_hz','stride_length',
           'all_air','mean_support_feet','vertical_std','vertical_velocity_rms','slip_distance',
           'p95_substep_force_proxy','matched_torque_square','matched_mechanical_power']
METHODS = ['H0','J0','J1','J2','J3']
# Two-sided95% Student t critical values, df1..9 (at most10 paired seeds).
T975 = {1:12.7062047364,2:4.3026527297,3:3.1824463053,4:2.7764451052,
        5:2.5705818356,6:2.4469118488,7:2.3646242510,8:2.3060041352,9:2.2621571629}


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def interval(values):
    values=np.asarray(values,dtype=float)
    if len(values)<2:
        return (None,None)
    center=float(values.mean())
    radius=float(T975[len(values)-1]*values.std(ddof=1)/np.sqrt(len(values)))
    return center-radius,center+radius


def wilson(successes, n):
    z=1.959963984540054
    p=successes/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return float(center-radius),float(center+radius)


def plot_results(out, seed_metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    panels=[('success','Success (%)',100),('matched_mechanical_power','Matched absolute mechanical power (W)',1),
            ('corr_front_lr','Front left/right contact correlation',1)]
    for row,terrain in enumerate(['flat','rough']):
        for col,(metric,label,scale) in enumerate(panels):
            ax=axes[row,col]
            for i,method in enumerate(METHODS):
                values=[r[metric]*scale for r in seed_metrics if r['method']==method and r['terrain']==terrain and r[metric] is not None]
                if values:
                    ax.scatter(i+np.linspace(-.1,.1,len(values)),values,s=15,alpha=.65)
                    center=np.mean(values);lo,hi=interval(values)
                    ax.plot([i-.18,i+.18],[center,center],color='black',lw=2)
                    if lo is not None:
                        ax.plot([i,i],[lo,hi],color='black',lw=1)
            ax.set_xticks(range(5),METHODS)
            ax.set_ylabel(label)
            ax.set_title(f'{terrain.capitalize()} evaluation')
            ax.grid(alpha=.2)
            if metric=='success':
                ax.set_ylim(-5,105)
            if metric=='corr_front_lr':
                ax.set_ylim(-1.1,1.1)
    fig.suptitle('Warm-start J comparison; seed dots, means and uncorrected 95% t intervals')
    fig.savefig(out/'main_comparison.png',dpi=160)
    plt.close(fig)


def analyze(raw, out):
    raw, out=Path(raw).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    spec=json.loads((raw/'spec.json').read_text())
    completion=json.loads((raw/'completion.json').read_text())
    assert completion['complete']
    seeds=spec['seeds']
    episodes=[]; feet=[]; seed_metrics=[]; audit_experience=[]; provenance=[]; bins={}
    for seed in seeds:
        for terrain in ['flat','rough']:
            for method in METHODS:
                folder=raw/'audits'/f'{method}-seed{seed}-{terrain}'
                result=json.loads((folder/'result.json').read_text())
                assert result['actual_device']=='cuda:0'
                assert len(result['rows'])==spec['episodes']
                for row in result['rows']:
                    episodes.append({k:v for k,v in row.items() if k!='feet'})
                    feet.extend(dict(method=method,seed=seed,terrain=terrain,episode=row['episode'],**f) for f in row['feet'])
                bins[method,seed,terrain]=[
                    dict(steps=sum(b['steps'] for b in result['bins'] if b['bin']==i),
                         torque=sum(b['torque_square_sum'] for b in result['bins'] if b['bin']==i),
                         work=sum(b['work_sum'] for b in result['bins'] if b['bin']==i)) for i in range(2)]
                audit_experience.append(dict(method=method,seed=seed,terrain=terrain,
                    episodes=result['episodes'],physical_steps=result['physical_steps'],seconds=result['seconds']))
                provenance.append(dict(method=method,seed=seed,terrain=terrain,
                    result_path=str((folder/'result.json').relative_to(ROOT)),result_sha256=sha(folder/'result.json'),
                    checkpoint=result['checkpoint'],checkpoint_sha256=result['checkpoint_sha256'],
                    reset_seed=result['reset_seed'],epsilon_seed=result['epsilon_seed'],
                    trace_hashes=result['traces'],terrain_sha256=result['terrain_sha256']))
                rs=result['rows']
                measured={k:mean([r.get(k) for r in rs]) for k in METRICS if not k.startswith('matched_')}
                fall_count=sum(r['fall'] for r in rs)
                bounds=wilson(fall_count,len(rs))
                seed_metrics.append(dict(method=method,seed=seed,terrain=terrain,episodes=len(rs),
                    gait_valid_episodes=sum(bool(r.get('gait_valid')) for r in rs),
                    fall_wilson_lower=bounds[0],fall_wilson_upper=bounds[1],
                    point_pass=measured['success']>=.95 and measured['fall']<=.05,**measured))
    for row in seed_metrics:
        own=bins[row['method'],row['seed'],row['terrain']]
        reference=bins['H0',row['seed'],row['terrain']]
        valid=all(b['steps']>=100 for b in own+reference)
        total=sum(b['steps'] for b in reference)
        weights=[b['steps']/total if total else 0. for b in reference]
        row.update(matched_valid=valid,matched_bin0_steps=own[0]['steps'],matched_bin1_steps=own[1]['steps'],
            reference_bin0_weight=weights[0],reference_bin1_weight=weights[1])
        for key,source in [('matched_torque_square','torque'),('matched_mechanical_power','work')]:
            row[key]=sum(w*b[source]/(b['steps']*.02) for w,b in zip(weights,own)) if valid else None
    summary=[]
    for terrain in ['flat','rough']:
        for method in METHODS:
            rs=[r for r in seed_metrics if r['terrain']==terrain and r['method']==method]
            record=dict(method=method,terrain=terrain,seeds=len(rs),point_passing_seeds=sum(r['point_pass'] for r in rs),
                gait_valid_episodes=sum(r['gait_valid_episodes'] for r in rs),matched_valid_seeds=sum(r['matched_valid'] for r in rs))
            for metric in METRICS:
                values=[r[metric] for r in rs if r[metric] is not None]
                lo,hi=interval(values)
                record.update({metric:mean(values),metric+'_n':len(values),metric+'_ci_low':lo,metric+'_ci_high':hi})
            summary.append(record)
    comparisons=[]
    pairs=[(m,'H0') for m in METHODS[1:]]+[('J1','J0'),('J3','J2'),('J2','J0'),('J3','J1')]
    lookup={(r['method'],r['seed'],r['terrain']):r for r in seed_metrics}
    for terrain in ['flat','rough']:
        for metric in METRICS:
            for a,b in pairs:
                diffs=[lookup[a,s,terrain][metric]-lookup[b,s,terrain][metric] for s in seeds
                       if lookup[a,s,terrain][metric] is not None and lookup[b,s,terrain][metric] is not None]
                lo,hi=interval(diffs)
                comparisons.append(dict(terrain=terrain,contrast=f'{a}-{b}',metric=metric,seeds=len(diffs),
                    difference=mean(diffs),ci_low=lo,ci_high=hi))
            diffs=[]
            for s in seeds:
                v=[lookup[m,s,terrain][metric] for m in ['J3','J2','J1','J0']]
                if all(x is not None for x in v):
                    diffs.append(v[0]-v[1]-v[2]+v[3])
            lo,hi=interval(diffs)
            comparisons.append(dict(terrain=terrain,contrast='(J3-J2)-(J1-J0)',metric=metric,seeds=len(diffs),
                difference=mean(diffs),ci_low=lo,ci_high=hi))
    persistence=[]
    for terrain in ['flat','rough']:
        for method in METHODS[1:]:
            for metric in ['corr_front_lr','corr_rear_lr','cycle_hz','stride_length','all_air']:
                pairs_=[(lookup['H0',s,terrain][metric],lookup[method,s,terrain][metric]) for s in seeds
                        if lookup['H0',s,terrain][metric] is not None and lookup[method,s,terrain][metric] is not None]
                x=np.array(pairs_)
                correlation=float(np.corrcoef(x.T)[0,1]) if len(x)>2 and np.all(x.std(axis=0)>0) else None
                persistence.append(dict(terrain=terrain,method=method,metric=metric,seeds=len(x),pearson=correlation))
    training=[]
    diagnostics=[]
    for seed in seeds:
        for method in METHODS[1:]:
            folder=raw/'paths'/f'{method}-seed{seed}'
            result=json.loads((folder/'result.json').read_text())
            assert not result['trial'] and not result['cold'] and len(result['diagnostics'])==spec['updates']
            own_audit=sum(r['physical_steps'] for r in audit_experience if r['method']==method and r['seed']==seed)
            training.append(dict(method=method,seed=seed,updates=spec['updates'],training_steps=result['executed_steps'],
                training_seconds=result['seconds'],final_audit_steps=own_audit,total_suffix_steps=result['executed_steps']+own_audit,
                completed_training_episodes=len(result['training_episodes']),
                completed_training_falls=sum(bool(e['terminated']) for e in result['training_episodes']),
                source=result['startup']['source'],source_sha256=result['startup']['source_sha256'],actual_device=result['actual_device']))
            diagnostics.extend(dict(method=method,seed=seed,**d) for d in result['diagnostics'])
    table(out/'episodes.csv',episodes)
    table(out/'feet.csv',feet)
    table(out/'seed_metrics.csv',seed_metrics)
    table(out/'summary.csv',summary)
    table(out/'paired_differences.csv',comparisons)
    table(out/'gait_persistence.csv',persistence)
    table(out/'experience.csv',training)
    table(out/'audit_experience.csv',audit_experience)
    table(out/'training_diagnostics.csv',diagnostics)
    operational=[]
    for label,folder_name,scope in [
            ('previous_functional_trials','development','previously_committed'),
            ('failed_timing_trial','timing-pilot','new_development'),
            ('successful_timing_trial','timing-pilot-v2','new_development')]:
        folder=raw.parent/folder_name
        if not folder.exists():
            continue
        path_folder=folder if folder_name=='development' else folder/'paths'
        train_steps=sum(json.loads(p.read_text())['executed_steps'] for p in path_folder.glob('*/result.json'))
        audit_steps=sum(json.loads(p.read_text())['physical_steps'] for p in (folder/'audits').glob('*/progress.json'))
        operational.append(dict(phase=label,scope=scope,training_steps=train_steps,audit_steps=audit_steps,
            validation_physics_steps=1200 if folder_name=='development' else 0,
            note='Failed timing trial preserved; excluded from final performance comparison' if folder_name=='timing-pilot' else 'Excluded from main performance comparison'))
    operational += [dict(phase='passive_audit_replay',scope='new_development',training_steps=0,audit_steps=0,
                        validation_physics_steps=200,note='100 saved actions on flat and rough; no NN updates'),
                    dict(phase='main_comparison',scope='new_main',training_steps=completion['training_steps'],
                        audit_steps=completion['audit_steps'],validation_physics_steps=0,
                        note='40 warm-start paths;20 source and80 final audits')]
    table(out/'operational_experience.csv',operational)
    (out/'provenance.json').write_text(json.dumps(dict(raw=str(raw.relative_to(ROOT)),
        specification=spec,source_audits=provenance,code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        delegated_inputs=json.loads((raw/'execution_inputs.json').read_text()) if (raw/'execution_inputs.json').exists() else None,
        calibration_sha256=sha(HERE/'calibration.json'),protocol_sha256=sha(HERE/'PROTOCOL.md')),indent=2))
    plot_results(out,seed_metrics)
    lines=['# A2：効率化コストと凹凸地形の2×2比較','',
        f"共通のH0歩行方策{len(seeds)}seedからJ0〜J3を各{spec['updates']}更新しました。冷開始の比較ではありません。最終方策と共通起点を平地・凹凸でそれぞれ{spec['episodes']}エピソード独立評価しました。開発・時間計測試行は以下の性能集計に含めません。",'',
        'J0=平地/A3×0.3、J1=平地/絶対機械仕事、J2=凹凸/A3×0.3、J3=凹凸/絶対機械仕事。H0は追加学習前の共通起点です。仕事コスト係数は事前校正値を固定しました。','',
        '![seed別の成功率・同速度域仕事率・前足接地相関](main_comparison.png)','']
    for terrain in ['flat','rough']:
        lines += [f"## {'平地' if terrain=='flat' else '未使用の凹凸'}での独立評価",'',
            '| 方式 | 成功率 | 転倒率 | 距離 m | 絶対仕事 J | 同速度域仕事率 W | 点推定合格seed |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for r in [r for r in summary if r['terrain']==terrain]:
            power='欠測' if r['matched_mechanical_power'] is None else f"{r['matched_mechanical_power']:.1f} ({r['matched_valid_seeds']}/{len(seeds)})"
            lines.append(f"| {r['method']} | {r['success']:.2%} | {r['fall']:.2%} | {r['distance']:.3f} | {r['work']:.0f} | {power} | {r['point_passing_seeds']}/{len(seeds)} |")
        lines += ['', '| 方式 | 前足左右相関 | 後足左右相関 | 周波数 Hz | 全足非接地率 | 胴体高さSD cm | 有効歩容episode |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for r in [r for r in summary if r['terrain']==terrain]:
            def fmt(k,scale=1):
                return '欠測' if r[k] is None else f'{r[k]*scale:.3f}'
            lines.append(f"| {r['method']} | {fmt('corr_front_lr')} | {fmt('corr_rear_lr')} | {fmt('cycle_hz')} | {fmt('all_air',100)}% | {fmt('vertical_std',100)} | {r['gait_valid_episodes']} |")
        lines += ['', '| 対応比較 | 指標 | 平均差 | 未補正95% t区間 | 有効seed |','| --- | --- | --- | --- | --- |']
        for c in comparisons:
            if c['terrain']!=terrain or c['contrast'].endswith('-H0') or c['metric'] not in ['success','matched_mechanical_power','corr_front_lr']:
                continue
            scale=100 if c['metric']=='success' else 1
            diff='欠測' if c['difference'] is None else f"{c['difference']*scale:+.3f}"
            bounds='欠測' if c['ci_low'] is None else f"{c['ci_low']*scale:+.3f}〜{c['ci_high']*scale:+.3f}"
            lines.append(f"| {c['contrast']} | {c['metric']}{' (pt)' if scale==100 else ''} | {diff} | {bounds} | {c['seeds']} |")
        lines += ['']
    lines += ['## 経験費用と範囲','',
        f"主学習は{sum(r['training_steps'] for r in training):,}step、最終監査は{sum(r['physical_steps'] for r in audit_experience if r['method']!='H0'):,}step、共通起点監査は{sum(r['physical_steps'] for r in audit_experience if r['method']=='H0'):,}stepです。本比較の実行時間は{completion['seconds']/60:.1f}分でした。CUDAのNN推論・更新とCPUのBox2D物理を4並列で実行しました。共通起点の過去の学習経験は新規経験に含めません。",'',
        '開発・計測試行の経験は[別表](operational_experience.csv)に記録しています。最初の計測試行では監査結果の相対パス処理に不具合があり、完了しませんでした。パスを絶対化して別出力先で再試行した記録を使用しています。失敗試行の経験も費用から隠していません。', '',
        '同速度域は0.75〜1.25m/s・pitch絶対値0.5rad以下です。各seed・評価地形の共通起点H0の2速度帯の時間比を固定して重み付けし、両帯100step以上の支持を要求します。表の括弧は有効seed数です。早期転倒による仕事低下を効率向上と解釈せず、成功率・生存時間・支持件数と併せて判断してください。','',
        '## 解釈上の限界','',
        'seed単位の未補正t区間であり、多重比較補正はしていません。32エピソードの点推定合格（成功率95%以上・転倒率5%以下）は安全認証ではなく、0転倒でもWilson95%上限は約10.7%です。独立評価データでcheckpointを選んでいません。',
        '既存10seed・既存歩容からの追加学習です。歩容の局所最適解への固定化、左右交互歩行の物理的必然性、3Dでの一般性はこの比較だけでは確認できません。凹凸上の胴体上下動には地面の高さの違いも含まれます。歩容の欠測・同速度域の支持不足はCSVに残しています。',
        'H0は学習前の共通起点であり、同予算で目的報酬だけを継続する追加学習対照ではありません。H0との差だけでは追加学習そのものの効果を分離できません。J間の対応比較が今回の主比較です。',
        '絶対機械仕事は電力消費そのものではなく、符号付き仕事や接触損失の全量でもありません。学習地形の影響と評価地形の影響は分離して表示しています。動的安定性・外乱回復の評価は今回行っていません。','',
        '[実験計画](../../PROTOCOL.md) / [seed別評価](seed_metrics.csv) / [対応差](paired_differences.csv) / [歩容保持相関](gait_persistence.csv) / [経験会計](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    expected=len(seeds)*10*spec['episodes']
    assert len(episodes)==expected and len(seed_metrics)==len(seeds)*10
    assert sum(r['training_steps'] for r in training)==len(seeds)*4*spec['updates']*2048
    assert sum(r['physical_steps'] for r in audit_experience)==sum(r['length'] for r in episodes)
    proof=dict(complete=True,training_paths=len(training),audits=len(audit_experience),episodes=len(episodes),
        seed_metric_rows=len(seed_metrics),training_steps=sum(r['training_steps'] for r in training),
        audit_steps=sum(r['length'] for r in episodes),raw_verified=bool(completion.get('verified',False)))
    (out/'completion.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=ROOT/'runs/locomotion2d-terrain-energy/main')
    parser.add_argument('--output',type=Path,default=HERE/'results/main')
    args=parser.parse_args()
    print(json.dumps(analyze(args.raw,args.output)))
