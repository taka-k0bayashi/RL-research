"""Publish feasibility and negative outcomes without selecting successful seeds."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run_experiment import sha


def table(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def build(raw):
    seeds=[];curves=[];experience=[];provenance=[]
    for method in ['composite','goal_only']:
        for seed in [0,1,2]:
            folder=raw/f'{method}-seed{seed}';r=json.loads((folder/'result.json').read_text());cfg=r['config']
            for ev in r['evaluations']:
                curves.append(dict(method=method,seed=seed,**ev))
                if ev['update']==cfg['updates']:seeds.append(dict(method=method,seed=seed,**ev,pass_feasibility=ev['success']>=.8))
            experience.append(dict(method=method,seed=seed,training_steps=r['executed_steps'],audit_steps=r['audit_steps'],all_steps=r['executed_steps']+r['audit_steps'],
                                   training_episodes=len(r['training_episodes']),training_falls=sum(a['terminated'] for a in r['training_episodes']),seconds=r['seconds'],actual_device=r['actual_device']))
            provenance.append(dict(method=method,seed=seed,source=str(folder),manifest_sha256=sha(folder/'manifest.json')))
    summary=[]
    for method in ['composite','goal_only']:
        for noise in [0.,1.]:
            rs=[r for r in seeds if r['method']==method and r['noise']==noise]
            summary.append(dict(method=method,noise=noise,seeds=3,success=float(np.mean([r['success'] for r in rs])),fall_rate=float(np.mean([r['fall_rate'] for r in rs])),
                                mean_distance=float(np.mean([r['mean_distance'] for r in rs])),normalized_rmse=float(np.mean([r['normalized_rmse'] for r in rs])),goal_fraction=float(np.mean([r['goal_fraction'] for r in rs])),
                                passing_seeds=sum(r['pass_feasibility'] for r in rs),feasible=sum(r['pass_feasibility'] for r in rs)>=2))
    return dict(seed_metrics=seeds,evaluation=curves,summary=summary,experience=experience),provenance


def analyze(raw,out):
    out.mkdir(parents=True,exist_ok=False);tables,pr=build(raw)
    for name,rs in tables.items():table(out/f'{name}.csv',rs)
    (out/'provenance.json').write_text(json.dumps(pr,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ['composite','goal_only']:
        curves=[r for r in tables['evaluation'] if r['method']==method and r['noise']==1.]
        steps=sorted({r['update'] for r in curves})
        for field,ax in zip(['success','fall_rate'],axes):ax.plot(steps,[np.mean([r[field] for r in curves if r['update']==t]) for t in steps],label=method)
    for field,ax in zip(['Walking success','Physical termination'],axes):ax.set(xlabel='PPO updates',ylabel=field,ylim=(0,1));ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    lines=['# A2平地歩行：PPOの成立性確認','','既存2D歩行実装をマージし、物理を変更せず通常の合成報酬PPOと速度追従のみのPPOを比較しました。各3seed・256更新・524,288学習ステップです。','',
           '成功は転倒せず10秒完了、前進5m以上、指令1m/sに対する正規化速度RMSE .5以下です。最終各64エピソードを評価しました。','',
           '![学習曲線](learning_curves.png)','','| 方法 | 探索ノイズ | 歩行成功 | 転倒 | 前進距離 | 正規化RMSE | 合格seed |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in tables['summary']:lines.append(f"| {r['method']} | {r['noise']:g} | {r['success']:.2%} | {r['fall_rate']:.2%} | {r['mean_distance']:.3f} | {r['normalized_rmse']:.3f} | {r['passing_seeds']}/3 |")
    lines+=['','## 成立性の判定','']
    for r in tables['summary']:
        if r['noise']==1.:lines.append(f"- {r['method']}：事前基準（確率的評価の成功率80%以上を2/3seed以上）を{'達成' if r['feasible'] else '未達'}。")
    lines+=['','この判定は既定の有限予算での結果です。未達の場合も環境で歩行が不可能だと結論しません。段階移行・技能保護のW0〜W3本比較はまだ実施していません。','',
            '## 実装・経験・限界','','ActorとCriticは独立64×64 Tanh MLP、Criticには残り時間を追加しました。転倒と時間切れを別フラグで記録し、どちらも有限タスクの終端として価値を0にします。rollout途中だけbootstrapします。Box2DはCPU逐次物理・16環境の同期収集で、方策推論とPPO更新はCUDAです。GPU物理やCPU16スレッドでの並列実行ではありません。','',
            '合成報酬はマージ元のA2既定重みを維持しました。目的のみはtracking_lin_vel×制御周期を使用します。停止時にも速度追従報酬は厳密な0ではなく、成功基準は報酬値とは別に距離・速度誤差・転倒で判定します。姿勢の安定テストは歩行成功の証拠として使いません。','',
            f"学習経験合計は{sum(r['training_steps'] for r in tables['experience']):,}、監査経験は{sum(r['audit_steps'] for r in tables['experience']):,}実行ステップです。両方式の学習予算は同じで、早期転倒したエピソードは即時resetして残りのrolloutを収集します。監査は私有CUDA乱数で学習探索を変更せず、決定論的/確率的評価を区別します。",'',
            'checkpointは全ネットワーク、正規化統計、Adam、PyTorch/CUDA乱数を含みます。ただしBox2D接触ソルバを保存しておらず、評価用checkpointであって厳密な学習再開を保証しません。3seed・単一の指令速度・平地だけの試行で、階段・G1・独立した安全制約・他環境への一般性は未検証です。','',
            '- [集計](summary.csv)・[seed別](seed_metrics.csv)・[学習曲線数値](evaluation.csv)・[経験会計](experience.csv)・[出所](provenance.json)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2))
