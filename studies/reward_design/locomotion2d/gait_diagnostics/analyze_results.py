"""Seed-level exploratory gait/recovery summaries with explicit missing counts."""
import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.protection_ablation.analyze_results import T95
from .run_diagnostics import HERE,sha

METRICS=['success','fall','distance','work','torque_square','vertical_std','vertical_range','vertical_velocity_rms','pitch_rms',
         'front_both_air','rear_both_air','all_air','mean_support_feet','normal_impulse','peak_substep_force_proxy',
         'p95_substep_force_proxy','slip_distance','corr_front_lr','corr_rear_lr','corr_diagonal_fl_rr','corr_diagonal_fr_rl','cycle_hz','stride_length']


def table(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def build(raw):
    episodes=[];feet=[];experience=[];provenance=[]
    for folder in sorted((raw/'paths').iterdir()):
        r=json.loads((folder/'result.json').read_text());episodes+=r['rows'];feet+=r['feet']
        experience.append({k:r[k] for k in ['method','seed','episodes','physical_steps','inference_calls','seconds','actual_device','max_replay_error']})
        provenance.append({k:r[k] for k in ['method','seed','checkpoint','checkpoint_sha256','source_audit','source_trace_sha256']})
    seed_rows=[]
    for method in [f'H{i}' for i in range(6)]:
        for seed in range(100,110):
            for branch in ['baseline','push_forward','push_backward']:
                rs=[r for r in episodes if r['method']==method and r['seed']==seed and r['branch']==branch]
                if not rs:continue
                row=dict(method=method,seed=seed,branch=branch,episodes=len(rs),gait_valid_episodes=sum(r['gait_valid'] for r in rs),
                         push_applied_episodes=sum(r['push_applied'] for r in rs),recovery_assessable_episodes=sum(r['recovery_assessable'] for r in rs))
                for key in METRICS:
                    values=[r[key] for r in rs if r.get(key) is not None]
                    row[key]=float(np.mean(values)) if values else None
                    row[key+'_valid_episodes']=len(values)
                recoverable=[r for r in rs if r['recovery_assessable']]
                row['recovery_rate']=float(np.mean([r['recovered'] for r in recoverable])) if recoverable else None
                row['recovered_episodes']=sum(bool(r['recovered']) for r in recoverable)
                for foot in ['FL_calf','FR_calf','RL_calf','RR_calf']:
                    fs=[r for r in feet if r['method']==method and r['seed']==seed and r['branch']==branch and r['foot']==foot]
                    row[foot+'_duty']=float(np.mean([r['duty_factor'] for r in fs])) if fs else None
                seed_rows.append(row)
    summary=[]
    for method in [f'H{i}' for i in range(6)]:
        for branch in ['baseline','push_forward','push_backward']:
            rs=[r for r in seed_rows if r['method']==method and r['branch']==branch]
            if not rs:continue
            row=dict(method=method,branch=branch,seeds=len(rs),episodes=sum(r['episodes'] for r in rs),
                     gait_valid_episodes=sum(r['gait_valid_episodes'] for r in rs),recovery_assessable_episodes=sum(r['recovery_assessable_episodes'] for r in rs))
            for key in METRICS+['recovery_rate',*['%s_duty'%f for f in ['FL_calf','FR_calf','RL_calf','RR_calf']]]:
                values=[r[key] for r in rs if r[key] is not None];row[key]=float(np.mean(values)) if values else None
                row[key+'_valid_seeds']=len(values)
            summary.append(row)
    paired=[]
    for method,ref in [('H1','H0'),('H2','H0'),('H4','H3'),('H5','H4'),('H4','H2')]:
        for branch in ['baseline','push_forward','push_backward']:
            for key in ['success','fall','work','corr_front_lr','corr_rear_lr','cycle_hz','stride_length','vertical_std','recovery_rate']:
                pick=lambda m:{r['seed']:r[key] for r in seed_rows if r['method']==m and r['branch']==branch and r[key] is not None}
                a,b=pick(method),pick(ref);seeds=sorted(a.keys()&b.keys());delta=np.array([a[s]-b[s] for s in seeds]);n=len(delta)
                mean=float(delta.mean()) if n else None;half=T95[n-1]*delta.std(ddof=1)/np.sqrt(n) if n>1 else None
                paired.append(dict(method=method,reference=ref,branch=branch,metric=key,paired_seeds=n,seed_ids=' '.join(map(str,seeds)),
                                   mean_difference=mean,unadjusted_t95_low=mean-half if half is not None else None,unadjusted_t95_high=mean+half if half is not None else None))
    return dict(summary=summary,seed_metrics=seed_rows,episodes=episodes,feet=feet,experience=experience,paired_differences=paired),provenance


def figure(raw,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(6,1,figsize=(11,9),sharex=True,layout='constrained')
    for i,ax in enumerate(axes):
        with np.load(raw/'paths'/f'H{i}-seed100'/'baseline-ep0.npz') as data:contact=data['contacts'].reshape(-1,4)
        ax.imshow(contact.T,origin='upper',aspect='auto',interpolation='nearest',cmap='Blues',vmin=0,vmax=1,
                  extent=[0,len(contact)*.005,3.5,-.5])
        ax.set_yticks(range(4),['FL','FR','RL','RR']);ax.set_ylabel(f'H{i}');ax.set_xlim(0,10)
    axes[0].set_title('Baseline contact raster: seed100 / episode0 (preselected example, not representative performance)')
    axes[-1].text(.99,-.37,'Dark blue: contact / light: no contact',transform=axes[-1].transAxes,ha='right',fontsize=9)
    axes[-1].set_xlabel('Time [s]');fig.savefig(out/'contact_raster.png',dpi=150);plt.close(fig)


def analyze(raw,out):
    tables,provenance=build(raw);out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():table(out/f'{name}.csv',rows)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    figure(raw,out)
    fmt=lambda x,percent=False:('欠測' if x is None else f'{x:.1%}' if percent else f'{x:.3f}')
    lines=['# A2の接地パターンと水平外乱回復：追加学習なしの診断','',
           'H0〜H5、既存seed100〜109、各16エピソード。既存の同じ初期状態とGaussianノイズで対応させた探索的診断です。追加学習・報酬変更・地形変更はありません。',
           'H0は目的のみ、H1/H2は効率化重み0.1/0.3固定、H3は従来の棄却、H4は棄却後の重み減衰、H5はさらに更新幅制御を加えた保存済み方策です。','',
           '## 外乱なしの歩容','','| 方式 | 成功率 | 前足左右の接地相関 | 後足左右の接地相関 | 周期 Hz | 歩幅 m | 高さ標準偏差 m | 絶対仕事 J |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:
        if r['branch']=='baseline':
            lines.append('| '+ ' | '.join([r['method'],fmt(r['success'],True),*[fmt(r[k]) for k in ['corr_front_lr','corr_rear_lr','cycle_hz','stride_length','vertical_std','work']]])+' |')
    lines+=['','## 外乱後の生存と操作的回復','','| 方式 | 方向 | 成功率 | 転倒率 | 回復率 | 回復判定対象episode |','| --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:
        if r['branch']!='baseline':lines.append(f"| {r['method']} | {r['branch']} | {fmt(r['success'],True)} | {fmt(r['fall'],True)} | {fmt(r['recovery_rate'],True)} | {r['recovery_assessable_episodes']}/{r['episodes']} |")
    baseline={r['method']:r for r in tables['summary'] if r['branch']=='baseline'}
    a,b=baseline['H0'],baseline['H2']
    pair=next(r for r in tables['paired_differences'] if r['method']=='H2' and r['reference']=='H0' and r['branch']=='baseline' and r['metric']=='corr_front_lr')
    own=[r['corr_front_lr'] for r in tables['seed_metrics'] if r['method']=='H2' and r['branch']=='baseline' and r['corr_front_lr'] is not None]
    lines+=['','## 今回確認できたこと','',
            f"H0とH2を比較すると、胴体高さの標準偏差は{a['vertical_std']:.4f}→{b['vertical_std']:.4f}m、評価軌跡の絶対仕事は{a['work']:.1f}→{b['work']:.1f}Jに減少しました。後者は生存時間の違いも含むため、同速度域での効率化の主張には元研究の比較も参照してください。",
            f"前足の左右接地相関は平均{a['corr_front_lr']:.3f}→{b['corr_front_lr']:.3f}で、H2−H0の未補正95%対応t区間は[{pair['unadjusted_t95_low']:.3f}, {pair['unadjusted_t95_high']:.3f}]でした。効率化で前足同期が一律に強まったという結果ではありません。H2のseed別平均は{min(own):.3f}〜{max(own):.3f}と大きく異なります。",
            '周期や歩幅のH2−H0の対応区間は0を含み、交互歩行の創発や歩行周波数の改善は確立していません。外乱後の生存率と操作的回復率も同じ順位にはならず、H2−H0の回復率の対応区間は前後両方向で0を含みます。効率化による安定性・頑健性の改善は、この試験では確立していません。',
            '', '## 解釈上の制約','',
            '接地相関が高いことと不自然さ、低いことと自然さを同一視しません。自己衝突・左右の支持幅・ロールのない2Dモデルで、観測された協調の違いを記述したものです。物理モデルが同期の原因か、3Dで交互歩行になるかは未検証です。',
            '周期・歩幅は2秒以降の接地イベントからの推定です。短い接地/非接地のチャタリングは周期検出のみ20msで処理し、イベント不足・定数系列の相関は欠測です。全足・全episode・有効数をCSVに残します。速度・姿勢・訪問状態の違いは残り、仕事量の低さだけで効率や歩容の良さを決めません。',
            '外乱は5秒時点の前後方向の単発インパルスのみです。全質量×0.3m/sの運動量変化を与え、同じ方策で閉ループ制御を継続します。外乱前は元監査との再生一致を確認しています。',
            '回復は、対応baselineが10秒完走する場合に、外乱後3秒以内に200ms平滑化の世界速度差±0.2m/s・pitch差±0.1radを1秒間維持し、10秒まで生存する操作的定義です。周期軌道の漸近安定性を測定・保証したものではありません。回復率は対象episodeに条件付けたseed平均で、全試行の成功率・転倒率と区別します。',
            '回復基準は位相不変ではなく、安全に歩き続けても位相がずれれば未回復となる可能性があります。外乱は時刻固定で全周期位相を試したものではなく、同じGaussianノイズでも各方策の探索標準偏差は異なります。',
            '接触力proxyは5msの法線インパルスから算出します。衝撃の連続時間最大値、衝突損失エネルギー、滑りによるエネルギー損失、電力消費は測定していません。',
            '16episode/seedでは稀な転倒率の精密推定はできません。seed単位の未補正対応t区間を併記し、既存の128episode評価をこの小標本の数値で置き換えません。凹凸環境での再学習・仕事量報酬・3D比較は次の別実験です。',
            '', '![接地パターンの事前固定例](contact_raster.png)','',
            '[プロトコルと関連研究](../README.md)・[seed別](seed_metrics.csv)・[足別](feet.csv)・[対応差](paired_differences.csv)・[経験費用](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return tables
