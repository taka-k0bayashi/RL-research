"""Offline decomposition of B2 return criteria and baseline-adjusted effects."""
import argparse,json,time
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import table,mean,interval
from studies.reward_design.locomotion2d.push_recovery.measure import ROOT,sha,BRANCHES
from studies.reward_design.locomotion2d.action_noise.analyze import METHODS

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'push_recovery/results'


def longest_run(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    return int(max(ends-starts,default=0))


def diagnose(features,fall):
    if len(features)<=250:
        return {c:dict(recovered=False,eligible=False,speed_fraction=None,pitch_fraction=None,
            longest_seconds=0.,pitch_mean=None,speed_mean=None) for c in ['speed','pitch','both']}
    smooth=lambda x:np.convolve(x,np.ones(10)/10,mode='valid')
    speed=smooth(features[:,6]);pitch=smooth(features[:,7])
    a=abs(speed-1)<=.2;b=abs(pitch)<=.2;out={}
    for criterion,mask in [('speed',a),('pitch',b),('both',a&b)]:
        found=False
        for end in range(309,min(401,len(features)+1)):
            if np.all(mask[end-59:end-9]):found=True;break
        out[criterion]=dict(recovered=bool(found and len(features)==500 and not fall),eligible=True,
            speed_fraction=float(a[250:391].mean()) if len(a)>250 else None,
            pitch_fraction=float(b[250:391].mean()) if len(b)>250 else None,
            longest_seconds=longest_run(mask[250:391])*.02,
            pitch_mean=float(pitch[250:391].mean()) if len(pitch)>250 else None,
            speed_mean=float(speed[250:391].mean()) if len(speed)>250 else None)
    return out


def run(out):
    start=time.perf_counter();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    for name,h in manifest.items():assert sha(SOURCE/name)==h,name
    provenance=json.loads((SOURCE/'provenance.json').read_text());rows=[];inputs=[];checked=0
    for entry in provenance['paths']:
        folder=ROOT/entry['path'];assert sha(folder/'result.json')==entry['result_sha256']
        result=json.loads((folder/'result.json').read_text())
        for r in result['rows']:
            path=folder/f"{r['branch']}-ep{r['episode']}.npz";assert sha(path)==result['traces'][path.name]
            with np.load(path) as data:flags=diagnose(data['features'],r['fall'])
            assert flags['both']['recovered']==bool(r['target_recovered'])
            checked+=1
            inputs.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
            for criterion,values in flags.items():
                rows.append(dict(method=r['method'],seed=r['seed'],branch=r['branch'],episode=r['episode'],criterion=criterion,
                    fall=r['fall'],**values))
    assert checked==3360
    seeds=[];summary=[]
    for method in METHODS:
        for branch in BRANCHES:
            for criterion in ['speed','pitch','both']:
                for seed in range(100,110):
                    rr=[r for r in rows if (r['method'],r['branch'],r['criterion'],r['seed'])==(method,branch,criterion,seed)];assert len(rr)==16
                    seeds.append(dict(method=method,seed=seed,branch=branch,criterion=criterion,
                        **{k:mean([r[k] for r in rr]) for k in ['recovered','eligible','speed_fraction','pitch_fraction','longest_seconds','pitch_mean','speed_mean']}))
                rr=[r for r in seeds if (r['method'],r['branch'],r['criterion'])==(method,branch,criterion)]
                lo,hi=interval([r['recovered'] for r in rr]);summary.append(dict(method=method,branch=branch,criterion=criterion,
                    recovered=mean([r['recovered'] for r in rr]),ci_low=lo,ci_high=hi))
    lookup={(r['method'],r['seed'],r['branch'],r['criterion']):r for r in seeds};differences=[]
    for criterion in ['speed','pitch','both']:
        for branch in BRANCHES[1:]:
            for a,b in [('J0','K0'),('J1','K0'),('J2','K1'),('J3','K1')]:
                values=[]
                for seed in range(100,110):
                    get=lambda m,br:lookup[m,seed,br,criterion]['recovered']
                    values.append((get(a,branch)-get(a,'baseline'))-(get(b,branch)-get(b,'baseline')))
                lo,hi=interval(values);differences.append(dict(contrast=f'({a}_push-{a}_baseline)-({b}_push-{b}_baseline)',
                    branch=branch,criterion=criterion,seeds=10,difference=mean(values),ci_low=lo,ci_high=hi))
    for name,data in [('episodes',rows),('seed_metrics',seeds),('summary',summary),('baseline_adjusted_differences',differences)]:table(out/f'{name}.csv',data)
    text=['# A2：速度・姿勢の復帰判定の分離（保存軌跡の再解析）','',
        'push_recoveryの全3,360軌跡を再解析しました。速度のみ・姿勢のみ・両条件に分け、元と同じ移動平均・連続期間・締切・10秒生存条件を適用しています。追加学習・物理シミュレーションはありません。','',
        '## seed106：無外乱時の判定','',
        '| 方式 | 速度のみ | 姿勢のみ | 両条件 | 平均世界速度 m/s | 平均pitch rad | 姿勢条件内の時間率 |','| --- | --- | --- | --- | --- | --- | --- |']
    for method in METHODS:
        get=lambda c:lookup[method,106,'baseline',c]
        r=get('both')
        text.append(f"| {method} | {get('speed')['recovered']:.2%} | {get('pitch')['recovered']:.2%} | {r['recovered']:.2%} | {r['speed_mean']:.3f} | {r['pitch_mean']:.3f} | {r['pitch_fraction']:.2%} |")
    text+=['','平均値・時間率は判定に使用する5秒以降から8秒までの10step移動平均列に対する記述統計です。姿勢条件が成立しないことと、転倒すること・速度追従できないことは別です。両条件の1秒連続成立は、各条件が別々の時刻に成立することより厳しい条件です。','',
        '## 外乱による変化の方式間差（両条件）','',
        '各seedで(J外乱−J無外乱)−(K外乱−K無外乱)を計算しました。','',
        '| 比較 | 外乱 | 差 pt | 未補正95%対応t区間 pt |','| --- | --- | --- | --- |']
    for r in differences:
        if r['criterion']=='both':text.append(f"| {r['contrast']} | {r['branch']} | {100*r['difference']:+.2f} | {100*r['ci_low']:+.2f}〜{100*r['ci_high']:+.2f} |")
    text+=['','各条件の全16episodeを分母にし、早期転倒や未評価時は復帰失敗に含めています。基準値を差し引いても残る効果を記述する比較であり、非線形な閉ループの物理機構や安定領域を測定したものではありません。既存10seedの探索的再解析で、区間は多重比較未補正です。閾値を事後的に変えて有意な結果を選ぶことはしていません。','',
        '外乱強度・位相の追加比較、摩擦・波長B3、頑健性保護付き効率化Cは未実施です。まずこの判定の解釈と、外乱許容範囲の測定を区別する必要があります。','',
        '[seed別](seed_metrics.csv) / [全方式・全条件](summary.csv) / [基準値を差し引いた対応差](baseline_adjusted_differences.csv)']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (out/'provenance.json').write_text(json.dumps(dict(source_manifest_sha256=sha(SOURCE/'manifest.json'),traces=inputs),indent=2))
    proof=dict(passed=True,saved_traces_verified=checked,combined_flags_exactly_reproduced=checked,episode_rows=len(rows),seed_rows=len(seeds),
        new_training_steps=0,new_physical_steps=0,seconds=time.perf_counter()-start)
    assert len(rows)==10080 and len(seeds)==630
    (out/'verification.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'},indent=2))
    print(json.dumps(proof))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HERE/'results');args=parser.parse_args();run(args.out)
