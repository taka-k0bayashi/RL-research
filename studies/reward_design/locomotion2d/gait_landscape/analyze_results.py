"""Reuse saved observations only; no policy execution or new physics."""
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.gait_diagnostics.analyze_results import table
from .metrics import partial_state,phase_return,contact_components,check_definitions,SCALES,STATE_NAMES

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
SOURCE=ROOT/'runs/locomotion2d-gait-diagnostics/paths'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze(out):
    start=time.perf_counter();assert check_definitions()['passed']
    old=ROOT/'studies/reward_design/locomotion2d/gait_diagnostics/results'
    with (old/'seed_metrics.csv').open(encoding='utf-8',newline='') as f:seed_data=list(csv.DictReader(f))
    correlations=[]
    for metric in ['corr_front_lr','corr_rear_lr','cycle_hz','stride_length','all_air']:
        pick=lambda m:{int(r['seed']):float(r[metric]) for r in seed_data if r['method']==m and r['branch']=='baseline' and r[metric]!=''}
        a,b=pick('H0'),pick('H2');seeds=sorted(a.keys()&b.keys());r=float(np.corrcoef([a[s] for s in seeds],[b[s] for s in seeds])[0,1])
        correlations.append(dict(metric=metric,seeds=len(seeds),pearson=r))
    decomposition=[]
    for seed in range(100,110):
        for episode in range(16):
            files=[SOURCE/f'{m}-seed{seed}'/f'baseline-ep{episode}.npz' for m in ['H0','H2']]
            data=[np.load(f) for f in files]
            try:
                if any(len(d['features'])!=500 or d['ends'][-1,0] for d in data):continue
                a,b=[contact_components(d['contacts'].reshape(-1,4)[400:,:2]) for d in data]
                row=dict(seed=seed,episode=episode,delta_duty=b['duty_component']-a['duty_component'],
                         delta_covariance=b['covariance']-a['covariance'],delta_both_air=b['both_air']-a['both_air'])
                assert abs(row['delta_duty']+row['delta_covariance']-row['delta_both_air'])<1e-12
                decomposition.append(row)
            finally:
                for d in data:d.close()
    phases=[];provenance=[]
    for seed in range(100,110):
        for method in [f'H{i}' for i in range(6)]:
            folder=SOURCE/f'{method}-seed{seed}';meta=json.loads((folder/'result.json').read_text())
            provenance.append(dict(method=method,seed=seed,result_sha256=sha(folder/'result.json'),traces=meta['traces']))
            for episode in range(16):
                with np.load(folder/f'baseline-ep{episode}.npz') as data:reference=partial_state(data)
                for branch in ['baseline','push_forward','push_backward']:
                    with np.load(folder/f'{branch}-ep{episode}.npz') as data:
                        states=partial_state(data);fallen=bool(data['ends'][-1,0])
                    oldrow=next(r for r in meta['rows'] if r['episode']==episode and r['branch']==branch)
                    phases.append(dict(method=method,seed=seed,episode=episode,branch=branch,fall=fallen,
                                       old_recovered=oldrow['recovered'],**phase_return(reference,states,fallen)))
            print(f'{method} seed{seed} analyzed',flush=True)
    phase_seeds=[]
    for seed in range(100,110):
        for method in [f'H{i}' for i in range(6)]:
            for branch in ['baseline','push_forward','push_backward']:
                rows=[r for r in phases if r['method']==method and r['seed']==seed and r['branch']==branch and r['assessable']]
                phase_seeds.append(dict(method=method,seed=seed,branch=branch,assessable=len(rows),
                                        phase_return_rate=float(np.mean([r['returned'] for r in rows])) if rows else None,
                                        mean_post_distance=float(np.mean([r['mean_post_distance'] for r in rows])) if rows else None,
                                        old_return_rate=float(np.mean([r['old_recovered'] for r in rows])) if rows and branch!='baseline' else None))
    summary=[]
    for method in [f'H{i}' for i in range(6)]:
        for branch in ['baseline','push_forward','push_backward']:
            rows=[r for r in phase_seeds if r['method']==method and r['branch']==branch];valid=[r for r in rows if r['phase_return_rate'] is not None]
            oldrates=[r['old_return_rate'] for r in valid if r['old_return_rate'] is not None]
            summary.append(dict(method=method,branch=branch,valid_seeds=len(valid),assessable_episodes=sum(r['assessable'] for r in rows),
                                phase_return_rate=float(np.mean([r['phase_return_rate'] for r in valid])) if valid else None,
                                mean_post_distance=float(np.mean([r['mean_post_distance'] for r in valid])) if valid else None,
                                old_return_rate=float(np.mean(oldrates)) if oldrates else None))
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    contact_seeds=[]
    for seed in range(100,110):
        rows=[r for r in decomposition if r['seed']==seed]
        contact_seeds.append(dict(seed=seed,matched_episodes=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ['delta_duty','delta_covariance','delta_both_air']}))
    tables=dict(gait_persistence=correlations,matched_contact_decomposition=decomposition,contact_seed_decomposition=contact_seeds,phase_episodes=phases,phase_seed_metrics=phase_seeds,phase_summary=summary)
    for name,rows in tables.items():table(out/f'{name}.csv',rows)
    episode_d={k:float(np.mean([r[k] for r in decomposition])) for k in ['delta_duty','delta_covariance','delta_both_air']}
    d={k:float(np.mean([r[k] for r in contact_seeds])) for k in ['delta_duty','delta_covariance','delta_both_air']}
    assert abs(d['delta_duty']+d['delta_covariance']-d['delta_both_air'])<1e-12
    lines=['# A2の歩容保持・接地分解・部分状態での位相許容再評価','',
           '既存の2,880エピソードを再集計しました。新規学習・推論・物理シミュレーションはありません。歩容の局所最適解への固定化や物理モデルの因果効果を確認する実験ではありません。','',
           '## H0とH2のseed間の相関','','| 指標 | Pearson相関 | seed数 |','| --- | --- | --- |']
    for r in correlations:lines.append(f"| {r['metric']} | {r['pearson']:.3f} | {r['seeds']} |")
    lines+=['','## 両前足が浮く時間の恒等式による分解','',
            f"両方式が10秒完走した{len(decomposition)}組を同じ2〜10秒の窓で比較しました。seedを等重みにしたH2−H0の差は{d['delta_both_air']*100:.3f}ポイント、接地時間率の成分{d['delta_duty']*100:.3f}ポイント、共分散の成分{d['delta_covariance']*100:.3f}ポイントです。全組で恒等式の誤差は1e-12未満でした。記述的な分解であり、因果効果や媒介効果の分解ではありません。",
            f"156組を直接等重みにした場合は、順に{episode_d['delta_both_air']*100:.3f}、{episode_d['delta_duty']*100:.3f}、{episode_d['delta_covariance']*100:.3f}ポイントです。完走する組数がseedごとに異なるため、二つの集計には小さな差があります。",'',
            '## 部分状態での位相許容指標','','| 方式 | 条件 | 対象episode | 従来回復率 | 部分状態の復帰率 | 平均距離 |','| --- | --- | --- | --- | --- | --- |']
    for r in summary:
        oldrate='対象外' if r['old_return_rate'] is None else f"{r['old_return_rate']:.1%}"
        rate='欠測' if r['phase_return_rate'] is None else f"{r['phase_return_rate']:.1%}"
        distance='欠測' if r['mean_post_distance'] is None else f"{r['mean_post_distance']:.3f}"
        lines.append(f"| {r['method']} | {r['branch']} | {r['assessable_episodes']} | {oldrate} | {rate} | {distance} |")
    lines+=['','## 解釈と限界','',
            '使った8次元状態は胴体高さ、世界座標の前後/上下速度、pitch、胴体に対する4足の前後位置です。関節状態や足の高さが保存されていないため、完全状態の周期軌道への距離ではありません。参照集合も周期軌道と同定しておらず、対応する外乱なしの2〜5秒の確率的軌跡です。',
            '各次元を[0.05m,0.5m/s,0.5m/s,0.2rad,0.15m×4]で割り、参照集合への最小RMS距離を計算します。距離1以下を1秒間保ち、外乱後3秒以内に復帰し、10秒まで生存することを要求します。これは保存データへの事後的な追加指標で、従来指標と閾値の厳しさは同一ではありません。',
            'baselineの後半も同じ参照集合で評価し、参照が将来の通常歩行をどの程度覆うかを表示します。平行移動には不変ですが、時系列として一貫しない参照位相への飛び移りも許すため、復帰率を動的安定性や制御技能の証明に使えません。',
            '新しい復帰率は多くの条件でほぼ100%に達しており、この尺度と閾値では方式を区別する力が限定的です。従来指標の未回復がすべて位相ずれだったと判断せず、平均距離と部分状態への射影による情報欠落も確認する必要があります。',
            '既存seedの探索的再集計です。高い歩容相関は経路依存性と整合しますが、局所最適化による固定化や歩容間の性能障壁を直接証明しません。',
            '', '[元の歩容診断](../../gait_diagnostics/results/RESULTS.md)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    proof=dict(complete=True,matched_episodes=len(decomposition),phase_episode_rows=len(phases),new_training_steps=0,new_physics_steps=0,
               seconds=time.perf_counter()-start,contact_identity_max_error=max(abs(r['delta_duty']+r['delta_covariance']-r['delta_both_air']) for r in decomposition),definitions=check_definitions())
    (out/'completion.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({f.name:sha(f) for f in out.iterdir() if f.is_file()},indent=2))
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'results');a=p.parse_args();print(json.dumps(analyze(a.output)))
