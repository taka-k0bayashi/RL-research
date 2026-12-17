"""Seed-unit paired performance and separately calibrated self-return metrics."""
import json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,mean,interval
from studies.reward_design.locomotion2d.action_noise.analyze import METHODS
from .measure import ROOT,sha,BRANCHES

FIELDS=['success','fall','survival_seconds','distance','body_rmse','world_rmse','post_world_rmse','work','torque_square',
    'target_recovery_all','target_assessable','push_applied']


def analyze(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];window_rows=[];thresholds=[];provenance=[];costs=[]
    for seed in range(100,110):
        for method in METHODS:
            folder=raw/'paths'/f'{method}-seed{seed}'
            result=json.loads((folder/'result.json').read_text());window=json.loads((folder/'windows.json').read_text())
            rows.extend(dict(r,target_recovery_all=bool(r['target_recovered'])) for r in result['rows'])
            window_rows.extend(window['rows']);thresholds.extend(window['thresholds'])
            provenance.append(dict(path=str(folder.relative_to(ROOT)),result_sha256=sha(folder/'result.json'),window_sha256=sha(folder/'windows.json'),
                checkpoint=result['checkpoint'],checkpoint_sha256=result['checkpoint_sha256'],source_traces=result['source_traces']))
            costs.append(dict(method=method,seed=seed,baseline_replay_episodes=16,push_episodes=32,
                **{k:result[k] for k in ['seconds','baseline_replay_steps','push_steps','physical_steps','training_steps']}))
    seeds=[];summary=[]
    for method in METHODS:
        for branch in BRANCHES:
            for seed in range(100,110):
                rr=[r for r in rows if (r['method'],r['branch'],r['seed'])==(method,branch,seed)];assert len(rr)==16
                seeds.append(dict(method=method,seed=seed,branch=branch,**{k:mean([r[k] for r in rr]) for k in FIELDS}))
            ss=[r for r in seeds if r['method']==method and r['branch']==branch]
            item=dict(method=method,branch=branch,seeds=10)
            for k in FIELDS:
                values=[r[k] for r in ss if r[k] is not None];lo,hi=interval(values)
                item.update({k:mean(values),k+'_ci_low':lo,k+'_ci_high':hi})
            summary.append(item)
    lookup={(r['method'],r['branch'],r['seed']):r for r in seeds};pairs=[]
    for branch in BRANCHES:
        for a,b in [('K0','H0'),('K1','K0'),('J0','K0'),('J1','K0'),('J2','K1'),('J3','K1')]:
            for k in FIELDS:
                values=[lookup[a,branch,s][k]-lookup[b,branch,s][k] for s in range(100,110) if lookup[a,branch,s][k] is not None and lookup[b,branch,s][k] is not None]
                lo,hi=interval(values);pairs.append(dict(contrast=f'{a}-{b}',branch=branch,metric=k,seeds=len(values),difference=mean(values),ci_low=lo,ci_high=hi))
    for method in METHODS:
        for branch in BRANCHES[1:]:
            for k in FIELDS:
                values=[lookup[method,branch,s][k]-lookup[method,'baseline',s][k] for s in range(100,110) if lookup[method,branch,s][k] is not None and lookup[method,'baseline',s][k] is not None]
                lo,hi=interval(values);pairs.append(dict(contrast=branch+'-baseline',branch=method,metric=k,seeds=len(values),difference=mean(values),ci_low=lo,ci_high=hi))
    window_seeds=[];window_summary=[]
    for method in METHODS:
        for branch in BRANCHES:
            for length in [25,50]:
                for seed in range(100,110):
                    rr=[r for r in window_rows if (r['method'],r['branch'],r['length'],r['seed'])==(method,branch,length,seed)];assert len(rr)==8
                    valid=[r for r in rr if r['assessable']]
                    window_seeds.append(dict(method=method,branch=branch,length=length,seed=seed,assessable=len(valid),
                        recovery_rate=mean([r['recovered'] for r in valid])))
                ss=[r for r in window_seeds if (r['method'],r['branch'],r['length'])==(method,branch,length)]
                values=[r['recovery_rate'] for r in ss if r['recovery_rate'] is not None];lo,hi=interval(values)
                window_summary.append(dict(method=method,branch=branch,length=length,assessable=sum(r['assessable'] for r in ss),
                    seeds=len(values),recovery_rate=mean(values),ci_low=lo,ci_high=hi))
    for name,data in [('episodes',rows),('seed_metrics',seeds),('summary',summary),('paired_differences',pairs),('experience',costs),
        ('window_episodes',window_rows),('window_seed_metrics',window_seeds),('window_summary',window_summary)]:table(out/f'{name}.csv',data)
    (out/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
    (out/'provenance.json').write_text(json.dumps(dict(raw=str(raw.relative_to(ROOT)),paths=provenance),indent=2))
    pilot=[]
    for path in sorted((ROOT/'runs/locomotion2d-push-recovery').glob('pilot*/**/result.json')):
        r=json.loads(path.read_text());pilot.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),physical_steps=r['physical_steps'],baseline_replay_steps=r['baseline_replay_steps'],push_steps=r['push_steps'],seconds=r['seconds']))
    (out/'pilot_experience.json').write_text(json.dumps(dict(records=pilot,physical_steps=sum(r['physical_steps'] for r in pilot),training_steps=0),indent=2))
    execution=json.loads((raw/'execution.json').read_text())
    text=['# A2：効率化後の水平外乱と速度追従への復帰','',
        '7方式・既存10seed・各16episodeで平地の無外乱対照と前後外乱を比較しました。5秒時点に総質量×±0.3m/sの水平力積を胴体重心へ与え、観測を更新して閉ループ制御へ移ります。外乱前は保存済み行動で同じ軌跡を再現しています。','',
        '| 方式 | 無外乱の成功率 | 前向き外乱の転倒率 | 後向き外乱の転倒率 | 前向きの速度復帰率 | 後向きの速度復帰率 |','| --- | --- | --- | --- | --- | --- |']
    for method in METHODS:
        b,f,r=[next(x for x in summary if x['method']==method and x['branch']==branch) for branch in BRANCHES]
        text.append(f"| {method} | {b['success']:.2%} | {f['fall']:.2%} | {r['fall']:.2%} | {f['target_recovery_all']:.2%} | {r['target_recovery_all']:.2%} |")
    text+=['','速度復帰は世界座標速度1±0.2m/sかつ胴体pitch±0.2radの10step移動平均が、外乱後に1秒間連続して条件内に入り8秒までに終了し、10秒まで転倒しないことです。全16episodeを分母とし、外乱前の転倒も失敗に含めます。歩行位相の一致は要求しませんが、周期軌道の安定性を証明する指標ではありません。無外乱にも同じ判定を適用した値はCSVに記録しています。','',
        '## 効率化群と同予算の目的のみ対照：転倒率の対応差','',
        '| 比較 | 外乱 | 差 pt | 未補正95%対応t区間 pt |','| --- | --- | --- | --- |']
    for r in pairs:
        if r['contrast'] in ['J0-K0','J1-K0','J2-K1','J3-K1'] and r['branch']!='baseline' and r['metric']=='fall':
            text.append(f"| {r['contrast']} | {r['branch']} | {100*r['difference']:+.2f} | {100*r['ci_low']:+.2f}〜{100*r['ci_high']:+.2f} |")
    text+=['','## 自身の無外乱軌跡への時間窓による復帰','',
        '8次元の部分状態（高さ、世界vx/vz、pitch、4足の相対x）を用い、0.5秒・1秒窓の全体で共通の参照位相を使います。参照episode0〜3の2〜5秒、閾値校正episode4〜7の5〜10秒、評価episode8〜15を分離します。各方策・seed・窓長ごとに校正距離の95%分位を閾値とします。50連続窓が閾値以内となり8秒までに終了し、10秒まで生存する条件です。','',
        'この復帰率は各方策の通常運動への復帰を測ります。方策ごとの閾値や通常運動の変動が異なるため、絶対的な安定性のランキングには使いません。校正できない場合は未評価として件数を公開します。窓長によって50連続窓が覆う時間も異なります。','',
        '## 範囲・経験費用','',
        f"新規外乱評価2,240episode・{execution['push_steps']:,}制御stepに加え、無外乱再生1,120episode・{execution['baseline_replay_steps']:,}stepを使用しました。追加学習0step、本バッチ{execution['seconds']/60:.1f}分、CUDA推論・CPU物理・4並列です。試行は別表に計上しています。",'',
        '既存10seedを用いた探索的診断です。外乱は1強度・1時刻・平地のみで、未知の外乱全般への保証ではありません。外乱時の歩行位相は方策間で一致しません。区間はseed単位・未補正の95%対応t区間です。摩擦・波長B3と頑健性保護付き再学習Cは未実施です。','',
        '[計画](../PROTOCOL.md) / [seed別](seed_metrics.csv) / [対応差](paired_differences.csv) / [時間窓](window_summary.csv) / [経験費用](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4));x=np.arange(len(METHODS))
    for ax,metric,label in zip(axes,['fall','target_recovery_all'],['Fall (%)','Target recovery (%)']):
        for i,branch in enumerate(BRANCHES):ax.bar(x+(i-1)*.25,[100*next(r[metric] for r in summary if r['method']==m and r['branch']==branch) for m in METHODS],.25,label=branch)
        ax.set(xticks=x,xticklabels=METHODS,ylabel=label,ylim=(0,105))
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'push_recovery.png',dpi=160);plt.close(fig)
