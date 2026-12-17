"""Fixed-time nonfall curves; seed-paired effects and descriptive contact strata."""
import json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.action_noise.analyze import METHODS
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,mean,interval
from .measure import ROOT,sha,STRENGTHS,TIMES

FIELDS=['nonfall','fall','success','distance','survival_seconds','body_rmse','post_world_rmse','post_pitch_mean',
    'post_pitch_std','speed_return','work','torque_square']
ACTORS=['deterministic','learned']


def analyze(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];provenance=[];costs=[]
    for actor in ACTORS:
        for seed in range(100,110):
            for method in METHODS:
                folder=raw/'paths'/f'{method}-seed{seed}-{actor}';r=json.loads((folder/'result.json').read_text())
                assert len(r['rows'])==72;rows.extend(r['rows'])
                provenance.append(dict(path=str(folder.relative_to(ROOT)),sha256=sha(folder/'result.json'),checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256']))
                costs.append(dict(method=method,seed=seed,actor=actor,**{k:r[k] for k in ['seconds','physical_steps','prefix_generation_steps','unique_episodes','training_steps']}))
    seeds=[];summary=[];average_seeds=[];averages=[]
    for method in METHODS:
        for actor in ACTORS:
            for strength in STRENGTHS:
                for seconds in TIMES:
                    for seed in range(100,110):
                        rr=[r for r in rows if (r['method'],r['actor'],r['strength'],r['push_seconds'],r['seed'])==(method,actor,strength,seconds,seed)]
                        assert len(rr)==4
                        seeds.append(dict(method=method,actor=actor,strength=strength,push_seconds=seconds,seed=seed,
                            **{k:mean([r[k] for r in rr]) for k in FIELDS}))
                    rr=[r for r in seeds if (r['method'],r['actor'],r['strength'],r['push_seconds'])==(method,actor,strength,seconds)]
                    rec=dict(method=method,actor=actor,strength=strength,push_seconds=seconds,seeds=10)
                    for k in FIELDS:
                        v=[r[k] for r in rr if r[k] is not None];lo,hi=interval(v);rec.update({k:mean(v),k+'_ci_low':lo,k+'_ci_high':hi})
                    summary.append(rec)
                for seed in range(100,110):
                    rr=[r for r in seeds if (r['method'],r['actor'],r['strength'],r['seed'])==(method,actor,strength,seed)]
                    assert len(rr)==2
                    average_seeds.append(dict(method=method,actor=actor,strength=strength,seed=seed,nonfall=mean([r['nonfall'] for r in rr])))
                v=[r['nonfall'] for r in average_seeds if (r['method'],r['actor'],r['strength'])==(method,actor,strength)]
                lo,hi=interval(v);averages.append(dict(method=method,actor=actor,strength=strength,nonfall=mean(v),ci_low=lo,ci_high=hi))
    lookup={(r['method'],r['actor'],r['strength'],r['seed']):r['nonfall'] for r in average_seeds};differences=[]
    for actor in ACTORS:
        for strength in STRENGTHS:
            for a,b in [('K0','H0'),('K1','K0'),('J0','K0'),('J1','K0'),('J2','K1'),('J3','K1')]:
                for adjusted in [False,True]:
                    v=[]
                    for seed in range(100,110):
                        d=lookup[a,actor,strength,seed]-lookup[b,actor,strength,seed]
                        if adjusted:d-=lookup[a,actor,0.,seed]-lookup[b,actor,0.,seed]
                        v.append(d)
                    lo,hi=interval(v);differences.append(dict(actor=actor,strength=strength,contrast=f'{a}-{b}',zero_adjusted=adjusted,
                        difference=mean(v),ci_low=lo,ci_high=hi,seeds=10))
    groups={}
    for r in rows:
        key=tuple(r[k] for k in ['method','actor','strength','push_seconds','contact_mask'])
        groups.setdefault(key,[]).append(r)
    contacts=[dict(zip(['method','actor','strength','push_seconds','contact_mask'],key),episodes=len(rr),
        seeds=len(set(r['seed'] for r in rr)),nonfall=mean([r['nonfall'] for r in rr])) for key,rr in groups.items()]
    for name,data in [('episodes',rows),('seed_metrics',seeds),('summary',summary),('time_average_seed_metrics',average_seeds),
        ('time_average',averages),('paired_differences',differences),('contact_summary',contacts),('experience',costs)]:table(out/f'{name}.csv',data)
    (out/'provenance.json').write_text(json.dumps(dict(raw=str(raw.relative_to(ROOT)),paths=provenance),indent=2))
    pilot=[]
    for path in sorted((ROOT/'runs/locomotion2d-push-tolerance').glob('pilot*/**/result.json')):
        r=json.loads(path.read_text());pilot.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),seconds=r['seconds'],physical_steps=r['physical_steps'],unique_episodes=r['unique_episodes']))
    (out/'pilot_experience.json').write_text(json.dumps(dict(records=pilot,physical_steps=sum(r['physical_steps'] for r in pilot),training_steps=0),indent=2))
    execution=json.loads((raw/'execution.json').read_text())
    text=['# A2：外乱強度・時刻に対する非転倒率','',
        '既存7方式・10seedの凍結方策を、決定論的Actor、次に確率的Actorで評価しました。平地・1m/s・10秒、外乱時刻4.5秒と5.5秒、各時刻・強度4episodeです。水平力積は全身重心速度変化に換算した値です。','',
        '## 2時刻を等重みで平均した非転倒率','',
        'これは固定した2時刻の離散分布に対する平均であり、歩行位相の一様平均ではありません。強度0も同じ外乱後フィードバック経路で評価しています。']
    for actor in ACTORS:
        text+=['',f'### {actor}','','| 方式 | '+' | '.join(f'{a:+.2f}' for a in STRENGTHS)+' |','| --- | '+' | '.join(['---']*9)+' |']
        for method in METHODS:
            values=[next(r['nonfall'] for r in averages if (r['method'],r['actor'],r['strength'])==(method,actor,a)) for a in STRENGTHS]
            text.append('| '+method+' | '+' | '.join(f'{x:.2%}' for x in values)+' |')
    text+=['','![非転倒率と外乱強度](nonfall_curves.png)','','## 指標と解釈','',
        '主指標は10秒完走かつ非転倒です。絶対pitchが水平に近いことは要求しません。外乱前の転倒も主指標では失敗です。速度誤差・pitchの平均と標準偏差・速度のみの復帰時間を副指標とします。外乱後の状態統計は、その時点まで生存した軌跡の条件付き統計なので、非転倒率とは分けて解釈します。','',
        '各方式・seed・Actorで無外乱の共通履歴を生成し、各分岐の外乱直前まで同じ行動で完全一致させます。外乱後は強度0も含めて同じバッチの閉ループ推論に移ります。初期状態と標準正規乱数は対応させますが、訪問状態や接触、方式ごとの学習済み分散は異なります。従来B2とはActorのバッチ条件・時刻・標本数が違うため、旧データと混合して同一条件の比較としません。','',
        '接地状態は外乱直前の4bitマスク（FL,FR,RL,RRを下位bitから順）で記録します。接地状態別の件数と非転倒率は記述集計です。方策ごとに状態分布が異なり、少数例のセルもあるため、接地状態の因果効果や位相を揃えた比較とは解釈しません。','',
        'CIはseedを単位とする未補正95%対応t区間です。4episode/時刻・強度は探索的なスクリーニングで、稀な転倒の保証や厳密な許容限界の推定には不十分です。強度と非転倒率の単調性を仮定せず、全曲線を公開します。候補範囲内で破綻しない場合も、その先の安全性を保証しません。既存seedの再利用であり新規seedによる独立確認ではありません。','',
        '## 経験費用','',
        f"本比較は10,080評価episodeと共通履歴生成560episode、計{execution['unique_episodes']:,}episode・{execution['physical_steps']:,}制御stepです。履歴生成は{execution['prefix_generation_steps']:,}stepで別計上しています。追加学習0step、本バッチ{execution['seconds']/60:.1f}分、CUDA推論・CPU物理・4並列です。試行の費用は別表に記録しました。",'',
        '摩擦・地形波長B3と、頑健性保護付き効率化L0〜L4の学習は未実施です。[L群の設計](../ROBUST_EFFICIENCY_PLAN.md)は検証結果ではありません。','',
        '[計画](../PROTOCOL.md) / [時刻別](summary.csv) / [対応差](paired_differences.csv) / [接地状態別](contact_summary.csv) / [経験費用](experience.csv)']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,actor in zip(axes,ACTORS):
        for method in METHODS:
            ax.plot(STRENGTHS,[100*next(r['nonfall'] for r in averages if (r['method'],r['actor'],r['strength'])==(method,actor,a)) for a in STRENGTHS],marker='.',label=method)
        ax.set(title=actor,xlabel='Signed COM-equivalent impulse (m/s)',ylabel='Nonfall (%)',ylim=(-2,102));ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'nonfall_curves.png',dpi=160);plt.close(fig)
