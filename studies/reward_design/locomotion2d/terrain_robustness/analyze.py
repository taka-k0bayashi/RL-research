"""Frozen-policy difficulty curves, motor tradeoffs and held-out window recovery."""
import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,interval,mean
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from .measure import source,METHODS

T_BINS=np.array([0,.1,.25,.5,.75,1.000001])
V_BINS=np.array([0,.1,.5,1,2,5,10,20,np.inf])


def contrasts(rows,group_keys,metrics,reference_pairs):
    output=[]
    groups=sorted(set(tuple(r[k] for k in group_keys) for r in rows))
    for group in groups:
        rs=[r for r in rows if tuple(r[k] for k in group_keys)==group]
        lookup={(r['method'],r['seed']):r for r in rs}
        for a,b in reference_pairs:
            for metric in metrics:
                values=[lookup[a,s][metric]-lookup[b,s][metric] for s in range(100,110)
                    if (a,s) in lookup and (b,s) in lookup and lookup[a,s].get(metric) is not None and lookup[b,s].get(metric) is not None]
                lo,hi=interval(values)
                output.append(dict(zip(group_keys,group),contrast=f'{a}-{b}',metric=metric,seeds=len(values),
                    difference=mean(values),ci_low=lo,ci_high=hi))
    return output


def motor_metrics(torque,before,after,duration):
    if not len(torque):
        return {}
    velocity=np.stack([before,after],axis=-1)
    tq=torque[...,None]
    square=float(np.sum(torque**2)*.005)
    work=float(np.sum(abs(tq*velocity))*.0025)
    record=dict(torque_rms=float(np.sqrt(np.mean(torque**2))),
        velocity_rms=float(np.sqrt(np.mean(velocity**2))),mean_abs_velocity=float(np.mean(abs(velocity))),
        torque_square_rate=square/duration,mechanical_power=work/duration)
    for threshold,name in [(.1,'low01'),(.5,'low05')]:
        slow=abs(velocity)<threshold
        record[name+'_time_fraction']=float(slow.mean())
        record[name+'_torque_square_fraction']=float(np.sum((tq**2)*slow)*.5/np.sum(torque**2)) if square else None
    return record


def analyze(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    terrain_episodes=[];terrain_seeds=[];experience=[];provenance=[]
    for seed in range(100,110):
        for method in METHODS:
            for cm in [0,1,2,3,5]:
                if cm in [0,1]:
                    folder,record=source(method,seed,'flat' if cm==0 else 'rough')
                    original=record['rows'][:16];reused=True
                else:
                    folder=raw/'terrain'/f'{method}-seed{seed}-cm{cm}'
                    record=json.loads((folder/'result.json').read_text());original=record['rows'];reused=False
                assert len(original)==16
                rows=[dict(method=method,seed=seed,amplitude_cm=cm,episode=r['episode'],
                    **{k:r[k] for k in ['length','success','fall','survival_seconds','distance','body_rmse','world_rmse','work','torque_square','goal_fraction']}) for r in original]
                terrain_episodes.extend(rows)
                fields=['success','fall','survival_seconds','distance','body_rmse','world_rmse','work','torque_square','goal_fraction']
                terrain_seeds.append(dict(method=method,seed=seed,amplitude_cm=cm,episodes=16,reused=reused,
                    **{k:mean([r[k] for r in rows]) for k in fields}))
                selected_steps=sum(r['length'] for r in rows)
                experience.append(dict(stage='terrain',method=method,seed=seed,amplitude_cm=cm,reused=reused,
                    episodes=16,new_physics_steps=0 if reused else selected_steps,reused_physics_steps=selected_steps if reused else 0,
                    new_training_steps=0))
                provenance.append(dict(stage='terrain',method=method,seed=seed,amplitude_cm=cm,reused=reused,
                    result_path=str((folder/'result.json').relative_to(ROOT)),result_sha256=sha(folder/'result.json'),
                    checkpoint_sha256=record['checkpoint_sha256'],traces=record['traces']))
    motor=[];joint_rows=[];histograms=[]
    for seed in range(100,110):
        for method in METHODS:
            folder=raw/'joint'/f'{method}-seed{seed}'
            meta=json.loads((folder/'result.json').read_text());parts=[];features=[]
            for episode in range(16):
                with np.load(folder/f'episode{episode}.npz') as data:
                    parts.append(data['joints']);features.append(data['features'])
            values=np.concatenate(parts);f=np.concatenate(features)
            torque,before,after=values[:,:,0,:],values[:,:,1,:],values[:,:,2,:]
            limits=np.array(meta['effort_limits'])
            for selection in ['all','matched']:
                mask=np.ones(len(f),dtype=bool) if selection=='all' else (f[:,6]>=.75)&(f[:,6]<1.25)&(abs(f[:,7])<=.5)
                valid=int(mask.sum())>=100
                a,b,c=torque[mask],before[mask],after[mask]
                context=dict(method=method,seed=seed,selection=selection,steps=int(mask.sum()),valid=valid)
                metrics=motor_metrics(a,b,c,len(a)*.02) if valid else {}
                velocity=np.stack([b,c],axis=-1);normalized=abs(a[...,None])/limits[None,None,:,None]
                if valid:
                    metrics['high_torque_low01_fraction']=float(((normalized>=.25)&(abs(velocity)<.1)).mean())
                motor.append(dict(**context,**metrics))
                for joint,name in enumerate(meta['joint_names']):
                    jr=motor_metrics(a[:,:,joint:joint+1],b[:,:,joint:joint+1],c[:,:,joint:joint+1],len(a)*.02) if valid else {}
                    joint_rows.append(dict(**context,joint=name,**jr))
                if len(a):
                    tx=np.broadcast_to(normalized,velocity.shape).reshape(-1)
                    vx=abs(velocity).reshape(-1)
                    counts=np.histogram2d(tx,vx,bins=[T_BINS,V_BINS])[0]
                    assert counts.sum()==len(tx)
                    for i in range(5):
                        for j in range(8):
                            histograms.append(dict(**context,torque_bin=i,velocity_bin=j,count=int(counts[i,j]),
                                fraction=float(counts[i,j]/len(tx)),torque_low=T_BINS[i],torque_high=T_BINS[i+1],
                                velocity_low=V_BINS[j],velocity_high=str(V_BINS[j+1])))
            experience.append(dict(stage='joint_replay',method=method,seed=seed,amplitude_cm=0,reused=False,
                episodes=16,new_physics_steps=meta['physical_steps'],reused_physics_steps=0,new_training_steps=0))
            provenance.append(dict(stage='joint_replay',method=method,seed=seed,result_path=str((folder/'result.json').relative_to(ROOT)),
                result_sha256=sha(folder/'result.json'),traces=meta['traces'],source_result_sha256=meta['source_result_sha256']))
    phase_rows=[];thresholds=[];phase_seeds=[]
    for seed in range(100,110):
        for i in range(6):
            method=f'H{i}';folder=raw/'window'/f'{method}-seed{seed}'
            result=json.loads((folder/'result.json').read_text());phase_rows.extend(result['rows'])
            thresholds.extend(result['thresholds'])
            provenance.append(dict(stage='window',method=method,seed=seed,result_sha256=sha(folder/'result.json'),source_result_sha256=result['source_result_sha256'],source_traces=result['source_traces']))
            for length in [25,50]:
                for branch in ['baseline','push_forward','push_backward']:
                    selected=[r for r in result['rows'] if r['length']==length and r['branch']==branch]
                    valid=[r for r in selected if r['assessable']]
                    phase_seeds.append(dict(method=method,seed=seed,length=length,branch=branch,
                        heldout_episodes=len(selected),assessable_episodes=len(valid),
                        return_rate=mean([r['recovered'] for r in valid]),fall=mean([r['fall'] for r in selected]),
                        old_return_rate=mean([r['old_recovered'] for r in valid]) if branch!='baseline' else None,
                        within_threshold_fraction=mean([r['within_threshold_fraction'] for r in valid]),
                        mean_window_distance=mean([r['mean_window_distance'] for r in valid])))
    pairs=[('J1','J0'),('J3','J2'),('J2','J0'),('J3','J1')]
    terrain_pairs=contrasts(terrain_seeds,['amplitude_cm'],['success','fall','distance','work'],pairs)
    motor_pairs=contrasts(motor,['selection'],['torque_rms','velocity_rms','mean_abs_velocity','torque_square_rate',
        'mechanical_power','low01_time_fraction','low01_torque_square_fraction','high_torque_low01_fraction'],pairs)
    terrain_summary=[]
    for method in METHODS:
        for cm in [0,1,2,3,5]:
            rows=[r for r in terrain_seeds if r['method']==method and r['amplitude_cm']==cm]
            record=dict(method=method,amplitude_cm=cm,seeds=len(rows))
            for key in ['success','fall','survival_seconds','distance','work']:
                values=[r[key] for r in rows];lo,hi=interval(values)
                record.update({key:mean(values),key+'_ci_low':lo,key+'_ci_high':hi})
            terrain_summary.append(record)
    phase_summary=[]
    for method in [f'H{i}' for i in range(6)]:
        for length in [25,50]:
            for branch in ['baseline','push_forward','push_backward']:
                rows=[r for r in phase_seeds if r['method']==method and r['length']==length and r['branch']==branch]
                phase_summary.append(dict(method=method,length=length,branch=branch,
                    assessable_episodes=sum(r['assessable_episodes'] for r in rows),
                    return_rate=mean([r['return_rate'] for r in rows]),old_return_rate=mean([r['old_return_rate'] for r in rows]),
                    within_threshold_fraction=mean([r['within_threshold_fraction'] for r in rows])))
    for pilot_name in ['pilot','validation']:
        pilot=raw.parent/pilot_name
        if pilot.exists():
            records=[json.loads(p.read_text()) for p in pilot.glob('*/result.json')]
            experience.append(dict(stage='development_'+pilot_name,method='mixed',seed=100,amplitude_cm=None,
                reused=False,episodes=sum(r.get('episodes',0) for r in records),
                new_physics_steps=sum(r.get('physical_steps',0) for r in records),reused_physics_steps=0,new_training_steps=0))
    for name,rows in [('terrain_episodes',terrain_episodes),('terrain_seed_metrics',terrain_seeds),
        ('terrain_summary',terrain_summary),('terrain_paired_differences',terrain_pairs),('motor_seed_metrics',motor),
        ('motor_per_joint',joint_rows),('motor_histograms',histograms),('motor_paired_differences',motor_pairs),
        ('window_episodes',phase_rows),('window_thresholds',thresholds),('window_seed_metrics',phase_seeds),
        ('window_summary',phase_summary),('experience',experience)]:
        table(out/f'{name}.csv',rows)
    spec=json.loads((raw/'spec.json').read_text());execution=json.loads((raw/'execution.json').read_text())
    (out/'provenance.json').write_text(json.dumps(dict(spec=spec,raw=str(raw.relative_to(ROOT)),inputs=provenance,
        code_sha256={p.name:sha(p) for p in Path(__file__).resolve().parent.glob('*.py')}),indent=2))
    plot(out,terrain_summary,motor,histograms)
    report(out,terrain_summary,motor,motor_pairs,phase_summary,experience,execution)
    proof=dict(complete=True,terrain_conditions=250,new_terrain_conditions=150,terrain_episodes=len(terrain_episodes),
        joint_conditions=50,joint_replay_episodes=800,window_thresholds=len(thresholds),window_episode_rows=len(phase_rows),
        new_physics_steps=sum(r['new_physics_steps'] for r in experience),new_training_steps=0)
    (out/'completion.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
    return proof


def plot(out,summary,motor,histograms):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method in METHODS:
        rows=[r for r in summary if r['method']==method]
        axes[0].plot([r['amplitude_cm'] for r in rows],[r['success']*100 for r in rows],marker='o',label=method)
        axes[1].plot([r['amplitude_cm'] for r in rows],[r['fall']*100 for r in rows],marker='o',label=method)
    for ax,label in zip(axes,['Walking success (%)','Fall rate (%)']):
        ax.set_xlabel('Terrain amplitude upper bound (cm)');ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'difficulty_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    image=None
    for ax,method in zip(axes,['H0','J0','J1']):
        matrix=np.zeros((5,8));valid=0
        for seed in range(100,110):
            rows=[r for r in histograms if r['method']==method and r['seed']==seed and r['selection']=='matched' and r['valid']]
            if rows:
                valid+=1
                for r in rows:matrix[r['torque_bin'],r['velocity_bin']]+=r['fraction']
        matrix/=max(1,valid)
        image=ax.imshow(matrix,origin='lower',aspect='auto',vmin=0,vmax=.4)
        ax.set_title(f'{method}: same-speed, {valid} seeds');ax.set_xlabel('|joint velocity| (rad/s)')
        ax.set_xticks(range(8),['0-.1','.1-.5','.5-1','1-2','2-5','5-10','10-20','20+'],rotation=50)
        ax.set_yticks(range(5),['0-.1','.1-.25','.25-.5','.5-.75','.75-1']);ax.set_ylabel('|torque| / rated effort')
    fig.colorbar(image,ax=list(axes),label='Mean fraction of joint endpoint samples')
    fig.savefig(out/'torque_velocity.png',dpi=160);plt.close(fig)


def report(out,terrain,motor,pairs,phase,experience,execution):
    lines=['# A2：地形難易度・トルクと関節速度・時間窓での回復診断','',
        '新規学習はありません。H0・J0〜J3の既存10seed方策を使用しました。0/1cmは既存独立監査の先頭16エピソードを再利用し、2/3/5cmだけ各16エピソードを追加しました。トルクと角速度は平地の保存行動を再生して計測しました。','',
        '## 地形難易度','', '| 方式 | 0cm成功率 | 1cm | 2cm | 3cm | 5cm |','| --- | --- | --- | --- | --- | --- |']
    for method in METHODS:
        rows=[r for r in terrain if r['method']==method]
        lines.append('| '+method+' | '+' | '.join(f"{r['success']:.2%}" for r in rows)+' |')
    lines+=['','![地形難易度別評価](difficulty_curves.png)','',
        '各点は同じseed・初期状態・標準正規行動乱数・地形位相を使い、振幅だけを変えた評価です。新規振幅は未学習の評価条件で、2/3/5cmへの再学習や難易度調整はしていません。最大5cmの範囲での曲線であり、どの方策でも必ず破綻点を特定できるとは限りません。','',
        '## トルクと角速度','',
        '| 方式 | 有効seed | 同速度域仕事率 W | トルクRMS Nm | 関節速度RMS rad/s | 低速度時間率 | 低速度時のトルク二乗寄与率 |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for method in METHODS:
        rows=[r for r in motor if r['method']==method and r['selection']=='matched' and r['valid']]
        avg=lambda key:mean([r[key] for r in rows])
        lines.append(f"| {method} | {len(rows)} | {avg('mechanical_power'):.1f} | {avg('torque_rms'):.2f} | {avg('velocity_rms'):.3f} | {avg('low01_time_fraction'):.2%} | {avg('low01_torque_square_fraction'):.2%} |")
    lines+=['','![トルクと角速度の同時分布](torque_velocity.png)','',
        '低速度は|qdot|<0.1rad/s、感度分析は0.5rad/sです。トルクは減衰項を差し引く前のモータトルクです。関節ごとの前後角速度を0.5ずつ重み付けし、既存の台形則の絶対機械仕事と整合させています。RMSは全関節・観測時間の平均、仕事率とトルク二乗率は関節和です。',
        '同速度域は世界速度0.75〜1.25m/s、pitch絶対値0.5rad以下です。今回の同時分布はこの範囲内の観測時間をまとめたもので、前研究の2速度帯をH0比率で再重み付けした数値とは定義が異なります。因果的な速度固定ではありません。全関節を混ぜた図だけで機構を断定せず、関節別CSVとseed対応差も参照してください。','',
        '## 校正済み時間窓による回復','',
        '| 方式 | 窓 step | 条件 | 対象episode | 従来回復率 | 窓での復帰率 | 閾値内の窓の割合 |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for row in phase:
        fmt=lambda key:'欠測' if row[key] is None else f"{row[key]:.1%}"
        lines.append(f"| {row['method']} | {row['length']} | {row['branch']} | {row['assessable_episodes']} | {fmt('old_return_rate')} | {fmt('return_rate')} | {fmt('within_threshold_fraction')} |")
    lines+=['',
        '参照episode0〜3、閾値校正episode4〜7、評価episode8〜15を分離しました。参照・校正には10秒完走した外乱なし軌跡だけを使い、除外数は閾値CSVに記録しました。参照は2〜5秒、校正は5〜10秒です。窓25step（0.5秒）を主指標、50step（1秒）を感度分析とし、窓全体で共通の参照開始位相を選びます。校正距離の95パーセンタイルをmethod・seed・窓長ごとに固定しました。',
        '評価では閾値以下の窓が50個連続し、最後の窓が外乱後3秒以内に終わり、10秒まで非転倒であることを要求します。校正データの窓は重なっているため独立標本ではなく、95%の統計的安全保証や未使用軌跡の被覆保証にはなりません。外乱なしの評価軌跡も同じ指標で測定しています。',
        '状態は従来と同じ部分状態8次元で、完全な関節状態ではありません。各窓の中の時系列は整合しますが、隣り合う窓間では参照位相の飛び移りを禁止していません。基準軌跡も確率的な軌跡であり、周期軌道への漸近安定性の証明ではありません。','',
        '## 経験費用と限界','',
        f"新規の地形評価・保存行動再生・開発試行は合計{sum(r['new_physics_steps'] for r in experience):,}物理step、新規学習は0stepです。開発試行と本評価は経験会計で分離し、再利用した0/1cmの既存経験も別計上しています。本バッチの時間は{execution['seconds']/60:.1f}分でした。NN推論はCUDA、物理と保存行動再生はCPUです。",'',
        '既存seedを用いた探索的な診断です。各振幅は16episode/seedの評価であり、まれな転倒を認証する予算ではありません。仕事量の低下と頑健性の改善は分けて評価してください。トルク二乗の増加が実機の電力増加を意味するかは、巻線抵抗・トルク定数・駆動回路など未導入の情報が必要です。',
        '混合コストの学習、性能保護付き再学習、冷開始、3D比較は実施していません。','',
        '[計画](../PROTOCOL.md) / [地形seed別](terrain_seed_metrics.csv) / [同時分布のseed別](motor_seed_metrics.csv) / [関節別](motor_per_joint.csv) / [対応差](motor_paired_differences.csv) / [回復の閾値](window_thresholds.csv) / [経験会計](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
