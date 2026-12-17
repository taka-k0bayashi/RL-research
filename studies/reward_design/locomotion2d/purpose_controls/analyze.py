"""Matched2x3 continuation comparison; saved-data diagnostics kept separate."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,mean,interval
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.terrain_robustness.measure import source

HERE=Path(__file__).resolve().parent
OLD=ROOT/'studies/reward_design/locomotion2d/terrain_robustness/results'
METHODS=['H0','K0','K1','J0','J1','J2','J3']
FIELDS=['success','fall','survival_seconds','distance','body_rmse','world_rmse','work','torque_square','goal_fraction']


def read(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def analyze(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    episodes=[];provenance=[]
    for r in read(OLD/'terrain_episodes.csv'):
        episodes.append(dict(method=r['method'],seed=int(r['seed']),amplitude_cm=int(r['amplitude_cm']),
            episode=int(r['episode']),length=int(r['length']),
            **{k:(r[k]=='True' if k in ['success','fall'] else float(r[k])) for k in FIELDS}))
    for seed in range(100,110):
        for method in ['K0','K1']:
            for cm in [0,1,2,3,5]:
                folder=raw/'audits'/f'{method}-seed{seed}-cm{cm}'
                result=json.loads((folder/'result.json').read_text())
                assert len(result['rows'])==16
                episodes.extend(result['rows'])
                provenance.append(dict(method=method,seed=seed,amplitude_cm=cm,result_path=str((folder/'result.json').relative_to(ROOT)),
                    result_sha256=sha(folder/'result.json'),checkpoint=result['checkpoint'],checkpoint_sha256=result['checkpoint_sha256'],
                    terrain_sha256=result['terrain_sha256'],traces=result['traces']))
    seeds=[]
    for method in METHODS:
        for seed in range(100,110):
            for cm in [0,1,2,3,5]:
                rows=[r for r in episodes if r['method']==method and r['seed']==seed and r['amplitude_cm']==cm]
                assert len(rows)==16
                seeds.append(dict(method=method,seed=seed,amplitude_cm=cm,reused=method not in ['K0','K1'],
                    **{k:mean([r[k] for r in rows]) for k in FIELDS}))
    summary=[]
    for method in METHODS:
        for cm in [0,1,2,3,5]:
            rows=[r for r in seeds if r['method']==method and r['amplitude_cm']==cm]
            record=dict(method=method,amplitude_cm=cm,seeds=10)
            for k in FIELDS:
                values=[r[k] for r in rows];lo,hi=interval(values)
                record.update({k:mean(values),k+'_ci_low':lo,k+'_ci_high':hi})
            summary.append(record)
    lookup={(r['method'],r['seed'],r['amplitude_cm']):r for r in seeds}
    pairs=[('K0','H0'),('K1','H0'),('K1','K0'),('J0','K0'),('J1','K0'),('J2','K1'),('J3','K1'),('J2','J0'),('J3','J1')]
    differences=[]
    for cm in [0,1,2,3,5]:
        for metric in FIELDS:
            for a,b in pairs:
                values=[lookup[a,s,cm][metric]-lookup[b,s,cm][metric] for s in range(100,110)]
                lo,hi=interval(values)
                differences.append(dict(amplitude_cm=cm,contrast=f'{a}-{b}',metric=metric,seeds=10,
                    difference=mean(values),ci_low=lo,ci_high=hi))
            for a,b,label in [('J2','J0','A3'),('J3','J1','work')]:
                values=[lookup[a,s,cm][metric]-lookup[b,s,cm][metric]-lookup['K1',s,cm][metric]+lookup['K0',s,cm][metric] for s in range(100,110)]
                lo,hi=interval(values)
                differences.append(dict(amplitude_cm=cm,contrast=f'{label}:terrain_interaction_vs_goal',metric=metric,seeds=10,
                    difference=mean(values),ci_low=lo,ci_high=hi))
    noise=[];noise_joints=[];experience=[];diagnostics=[]
    for seed in range(100,110):
        for method in METHODS:
            if method in ['K0','K1']:
                folder=raw/'paths'/f'{method}-seed{seed}';checkpoint=folder/'step128.pt'
                result=json.loads((folder/'result.json').read_text())
                audit_steps=sum(r['length'] for r in episodes if r['method']==method and r['seed']==seed)
                experience.append(dict(stage='new_main',method=method,seed=seed,training_steps=result['executed_steps'],
                    audit_steps=audit_steps,updates=128,training_seconds=result['seconds'],
                    completed_training_falls=sum(bool(e['terminated']) for e in result['training_episodes']),
                    source=result['startup']['source'],source_sha256=result['startup']['source_sha256']))
                diagnostics.extend(dict(method=method,seed=seed,**d) for d in result['diagnostics'])
            else:
                _,meta=source(method,seed);checkpoint=ROOT/meta['checkpoint']
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            log_std=saved['policy']['log_std'].numpy();std=np.exp(np.clip(log_std,-3,1))
            noise.append(dict(method=method,seed=seed,mean_action_std=float(std.mean()),min_action_std=float(std.min()),
                max_action_std=float(np.max(std)),checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint)))
            noise_joints.extend(dict(method=method,seed=seed,joint_index=i,log_std=float(l),action_std=float(s)) for i,(l,s) in enumerate(zip(log_std,std)))
    pilot=raw.parent/'pilot'
    if pilot.exists():
        training=[json.loads(p.read_text()) for p in (pilot/'paths').glob('*/result.json')]
        audit_records=[json.loads(p.read_text()) for p in (pilot/'audits').glob('*/result.json')]
        experience.append(dict(stage='development',method='K0/K1',seed=100,training_steps=sum(r['executed_steps'] for r in training),
            audit_steps=sum(r['physical_steps'] for r in audit_records),updates=sum(len(r['diagnostics']) for r in training),
            training_seconds=sum(r['seconds'] for r in training),completed_training_falls=sum(bool(e['terminated']) for r in training for e in r['training_episodes']),
            note='Additional reward-route equivalence costs are recorded separately:8192 physical steps'))
        experience.append(dict(stage='reward_route_validation',method='both',seed=100,training_steps=0,
            audit_steps=8192,updates=0,training_seconds=0,completed_training_falls=None,note='Paired identical rollouts only; no optimizer updates; fall count not separately persisted'))
    kappa=[]
    for r in read(OLD/'motor_seed_metrics.csv'):
        if r['valid']!='True':
            continue
        torque,velocity,power=[float(r[k]) for k in ['torque_rms','velocity_rms','mechanical_power']]
        value=power/(8*torque*velocity)
        assert 0<=value<=1+1e-12
        kappa.append(dict(method=r['method'],seed=int(r['seed']),selection=r['selection'],
            torque_rms=torque,velocity_rms=velocity,mechanical_power=power,kappa=value,
            reconstruction_error=abs(8*torque*velocity*value-power)))
    log_parts=[]
    for selection in ['all','matched']:
        for a,b in [('J1','J0'),('J3','J2')]:
            for seed in range(100,110):
                aa=next(r for r in kappa if r['method']==a and r['seed']==seed and r['selection']==selection)
                bb=next(r for r in kappa if r['method']==b and r['seed']==seed and r['selection']==selection)
                values={k:float(np.log(aa[k]/bb[k])) for k in ['torque_rms','velocity_rms','kappa','mechanical_power']}
                error=abs(values['mechanical_power']-sum(values[k] for k in ['torque_rms','velocity_rms','kappa']))
                assert error<1e-12
                log_parts.append(dict(contrast=f'{a}-{b}',seed=seed,selection=selection,identity_error=error,**values))
    for name,rows in [('episodes',episodes),('seed_metrics',seeds),('summary',summary),('paired_differences',differences),
        ('action_noise',noise),('action_noise_joints',noise_joints),('experience',experience),('training_diagnostics',diagnostics),
        ('saved_J_kappa',kappa),('saved_J_log_work_decomposition',log_parts)]:
        table(out/f'{name}.csv',rows)
    execution=json.loads((raw/'execution.json').read_text())
    provenance_record=dict(raw=str(raw.relative_to(ROOT)),new_audits=provenance,
        prior_study_manifest_sha256=sha(OLD/'manifest.json'),prior_episodes_sha256=sha(OLD/'terrain_episodes.csv'),
        prior_motor_metrics_sha256=sha(OLD/'motor_seed_metrics.csv'),
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')})
    (out/'provenance.json').write_text(json.dumps(provenance_record,indent=2))
    plot(out,summary,noise)
    report(out,summary,differences,execution)
    proof=dict(complete=True,new_training_paths=20,new_training_steps=execution['training_steps'],new_audits=100,
        new_audit_episodes=1600,total_integrated_episodes=len(episodes),seed_metric_rows=len(seeds),
        saved_J_kappa_rows=len(kappa),max_kappa_identity_error=max(r['reconstruction_error'] for r in kappa))
    assert len(episodes)==5600 and len(seeds)==350 and execution['training_steps']==5242880
    (out/'completion.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2));return proof


def plot(out,summary,noise):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method in METHODS:
        rows=[r for r in summary if r['method']==method]
        for ax,key in zip(axes,['success','fall']):
            ax.plot([r['amplitude_cm'] for r in rows],[100*r[key] for r in rows],marker='o',label=method)
    for ax,label in zip(axes,['Walking success (%)','Fall rate (%)']):
        ax.set_xlabel('Terrain amplitude upper bound (cm)');ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'purpose_control_curves.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for i,method in enumerate(METHODS):
        values=[r['mean_action_std'] for r in noise if r['method']==method]
        ax.scatter(i+np.linspace(-.1,.1,10),values,s=20)
        ax.plot([i-.18,i+.18],[np.mean(values)]*2,color='black')
    ax.set_xticks(range(7),METHODS);ax.set_ylabel('Mean learned action standard deviation');ax.grid(alpha=.2)
    fig.savefig(out/'action_noise.png',dpi=160);plt.close(fig)


def report(out,summary,differences,execution):
    lines=['# A2：目的報酬のみの追加学習を含む2地形×3報酬の比較','',
        '共通H0の10seedから目的報酬のみのK0（平地）・K1（1cm凹凸）を各128更新しました。J0〜J3とH0起点の既存評価を統合し、同じ16エピソード・地形位相・reset seed・標準正規行動乱数で比較しています。新規学習20経路、5,242,880制御stepです。','',
        '| 学習地形 | 目的のみ | A3効率化 | 機械仕事効率化 |','| --- | --- | --- | --- |','| 平地 | K0 | J0 | J1 |','| 凹凸1cm | K1 | J2 | J3 |','',
        'H0は追加学習前の共通起点で、同予算の継続学習対照はK0・K1です。','',
        '## 地形難易度と成功率','', '| 方式 | 0cm | 1cm | 2cm | 3cm | 5cm |','| --- | --- | --- | --- | --- | --- |']
    for method in METHODS:
        rows=[r for r in summary if r['method']==method]
        lines.append('| '+method+' | '+' | '.join(f"{r['success']:.2%}" for r in rows)+' |')
    lines+=['','![目的のみの追加学習を含む難易度曲線](purpose_control_curves.png)','',
        '## 3cmでの対応差','', '| 比較 | 指標 | 差 pt | 未補正95%対応t区間 |','| --- | --- | --- | --- |']
    for r in differences:
        if r['amplitude_cm']==3 and r['contrast'] in ['K0-H0','K1-H0','K1-K0','J0-K0','J1-K0','J2-K1','J3-K1'] and r['metric'] in ['success','fall']:
            lines.append(f"| {r['contrast']} | {r['metric']} | {r['difference']*100:+.2f} | {r['ci_low']*100:+.2f}〜{r['ci_high']*100:+.2f} |")
    lines+=['',
        '対応比較の単位はseedです。学習地形を揃えたJ−Kは、目的のみの追加学習に対して効率化を導入した処理全体の差です。訪問状態・探索分散・Criticの学習経路なども変わるため、差だけで物理機構を特定できません。seedは既存10seedであり、独立した新規seedによる確認ではありません。','',
        '## 保存された探索分散','', '![各方策の学習された行動標準偏差](action_noise.png)','',
        'checkpoint内のclamp後log_stdを指数化し、8行動次元とseed別に記録しました。これは方策パラメータの診断で、決定論的Actorや共通分散による物理評価を代替しません。図だけで平均行動と探索ノイズの因果効果を分離することはできません。','',
        '## 既存J群の仕事分解','',
        '既存motor_seed_metrics.csvから各seedのκ=P/(8TV)を再計算しました。κは相関係数ではありません。全対象で0≤κ≤1と仕事率の再構成を確認し、J1/J0とJ3/J2のlog比をlog T＋log V＋logκに分解しました。seed平均の積は平均仕事率と同一とは限りません。これは保存済みデータの記述的恒等式であり、K群の新規同時計測や因果効果の分解ではありません。','',
        '## 経験会計と範囲','',
        f"本学習は{execution['training_steps']:,}step、新規の独立地形評価は{execution['audit_steps']:,}step、本バッチの所要時間は{execution['seconds']/60:.1f}分です。NNはCUDA、物理はCPUで4並列です。開発試行と報酬経路の一致検査は別表に計上しています。既存J/H0を新規学習として数えていません。",'',
        '各振幅は16episode/seedです。まれな転倒の認証や全環境の能力維持を保証する試験ではありません。標準正規乱数は共通ですが、学習された分散と訪問状態は方策ごとに異なります。未補正の区間を多数報告しており、都合の良い指標だけを選んで一般的優位性を主張しません。',
        '実験Bの決定論的/共通分散・外乱・摩擦・波長の物理評価、実験Cの頑健性保護付き学習は未実施です。[次段階の設計](../NEXT_EXPERIMENTS.md)に分離しています。','',
        '[計画](../PROTOCOL.md) / [seed別](seed_metrics.csv) / [対応差](paired_differences.csv) / [探索分散](action_noise_joints.csv) / [既存Jのκ](saved_J_kappa.csv) / [経験会計](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
