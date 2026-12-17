"""Offline verification of retained states, rejection criteria and effective learning."""
import json,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from studies.reward_design.locomotion2d.robust_efficiency.verify import equal
from studies.reward_design.locomotion2d.robust_efficiency.settings import METHODS,GOAL_DROP,FALL_INCREASE,UNCERTAINTY
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.terrain_energy.analyze_main import mean,table

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'robust_efficiency/results'


def run():
    started=time.perf_counter();out=HERE/'results';out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    for name,h in manifest.items():assert sha(SOURCE/name)==h,name
    provenance=json.loads((SOURCE/'provenance.json').read_text());raw=ROOT/provenance['raw']
    endpoints=[];checks=[];inputs=[];decisions=0
    for seed in range(100,110):
        for method in METHODS:
            folder=raw/'paths'/f'{method}-seed{seed}';path=folder/'result.json';r=json.loads(path.read_text())
            inputs.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
            source_path=ROOT/r['startup']['source'];source=torch.load(source_path,map_location='cpu',weights_only=True)
            inputs.append(dict(path=str(source_path.relative_to(ROOT)),sha256=sha(source_path)))
            for d in r['decisions']:
                decisions+=1;bad=[]
                for c in d['checks']:
                    goal=c['goal_fraction_difference']-UNCERTAINTY*c['goal_fraction_se'] < -GOAL_DROP
                    fall=c['fall_difference']+UNCERTAINTY*c['fall_se'] > FALL_INCREASE
                    assert c['passed']==(not goal and not fall)
                    if goal or fall:bad.append(c['case'])
                    checks.append(dict(method=method,seed=seed,block=d['block'],case=c['case'],
                        goal_failed=goal,fall_failed=fall,either_failed=goal or fall,
                        goal_difference=c['goal_fraction_difference'],fall_difference=c['fall_difference']))
                assert d['accepted']==(not bad)
                d['failed_cases']=bad
            for endpoint,update in [('final',128),('budget',r['budget_endpoint']['update'])]:
                path=folder/f'step{update}.pt';state=torch.load(path,map_location='cpu',weights_only=True)
                inherited={k:equal(state[k],source[k]) for k in ['policy','optimizer','torch_rng','cuda_rng']}
                selected=[d for d in r['decisions'] if d['update']<=update];adopted=[d for d in selected if d['accepted']]
                if not adopted:assert all(inherited.values())
                endpoints.append(dict(method=method,seed=seed,endpoint=endpoint,attempted_updates=update,
                    candidates=len(selected),accepted=len(adopted),rejected=len(selected)-len(adopted),
                    accepted_update_blocks=len(adopted)*16,final_confidence=state['confidence'],
                    accepted_mean_confidence=mean([d['confidence_before'] for d in adopted]),
                    first_accepted_update=min((d['update'] for d in adopted),default=None),
                    policy_equals_source=inherited['policy'],optimizer_equals_source=inherited['optimizer'],
                    torch_rng_equals_source=inherited['torch_rng'],cuda_rng_equals_source=inherited['cuda_rng'],
                    full_learner_equals_source=all(inherited.values())))
                inputs.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    assert decisions==400 and len(endpoints)==100
    summary=[]
    for method in METHODS:
        for endpoint in ['final','budget']:
            rr=[r for r in endpoints if r['method']==method and r['endpoint']==endpoint]
            summary.append(dict(method=method,endpoint=endpoint,candidates=sum(r['candidates'] for r in rr),
                accepted=sum(r['accepted'] for r in rr),rejected=sum(r['rejected'] for r in rr),
                unchanged_policy_seeds=sum(r['policy_equals_source'] for r in rr),
                unchanged_full_learner_seeds=sum(r['full_learner_equals_source'] for r in rr),
                mean_attempted_updates=mean([r['attempted_updates'] for r in rr]),
                mean_accepted_updates=mean([r['accepted_update_blocks'] for r in rr]),
                mean_final_confidence=mean([r['final_confidence'] for r in rr])))
    failures=[]
    for method in ['L2','L3','L4']:
        for case in sorted({r['case'] for r in checks if r['method']==method}):
            rr=[r for r in checks if r['method']==method and r['case']==case]
            failures.append(dict(method=method,case=case,checks=len(rr),goal_failed=sum(r['goal_failed'] for r in rr),
                fall_failed=sum(r['fall_failed'] for r in rr),both_failed=sum(r['goal_failed'] and r['fall_failed'] for r in rr),
                either_failed=sum(r['either_failed'] for r in rr)))
    for name,rows in [('endpoints',endpoints),('summary',summary),('checks',checks),('failures',failures)]:table(out/f'{name}.csv',rows)
    l4=next(r for r in summary if r['method']=='L4' and r['endpoint']=='budget')
    assert l4['accepted']==0 and l4['unchanged_full_learner_seeds']==10
    text=['# A2：保護による学習停滞の保存状態監査','',
        'robust_efficiencyの400採否と100の最終/予算内checkpointを再解析しました。追加学習・物理実行・NN推論はなく、CPU上で保存テンソルを比較しています。','',
        '## 試行された更新と実際に保持された更新','',
        '| 方式 | 時点 | 候補数 | 採用数 | 棄却数 | 起点と学習器状態が同じseed | 平均試行更新数 | 平均採用更新数 |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in summary:
        text.append(f"| {r['method']} | {r['endpoint']} | {r['candidates']} | {r['accepted']} | {r['rejected']} | {r['unchanged_full_learner_seeds']}/10 | {r['mean_attempted_updates']:.1f} | {r['mean_accepted_updates']:.1f} |")
    text+=['','予算内のL4は全10seedでActor・Critic・正規化・Adam・Torch CPU/CUDA乱数が共通H0と完全一致しました。高い頑健性は初期技能の保持によるもので、予算内に新たな効率化技能を獲得した証拠ではありません。信頼係数qは棄却により変化しており、この一致判定には含めません。制御器の状態まで起点と同じという意味ではありません。採用更新数は採用ブロックの更新数の合計であり、パラメータ移動量ではありません。','',
        '## 棄却条件の内訳','',
        '| 方式 | 環境 | 目的性能不合格 | 転倒不合格 | 両方 | どちらか |','| --- | --- | --- | --- | --- | --- |']
    for r in failures:text.append(f"| {r['method']} | {r['case']} | {r['goal_failed']} | {r['fall_failed']} | {r['both_failed']} | {r['either_failed']} |")
    text+=['','同じ候補が複数環境・両条件に失敗することがあるため、環境別の件数を合計して棄却数と呼びません。各条件は元の平均差±1標準誤差の規則から再計算しています。判定不合格は真の性能低下と同義ではなく、評価誤差の影響を含み得ます。','',
        '## 次の比較','',
        'この監査は最適化の限界・物理的な両立限界・有限標本の誤判定を識別しません。特にqを小さくしても平地の目的学習の更新は残るため、効率化を弱める操作と、全更新量の縮小、保護環境の勾配の導入を分けて比較する必要があります。','',
        '[M群の実行前設計](../M_COMPARISON.md)に続く比較は、[protected_directions](../../protected_directions/results/RESULTS.md)で実装・実行・検証を完了しました。保護環境を同じ平地・1cm・3cmに固定した候補生成方式の比較です。','',
        '[seed別状態照合](endpoints.csv) / [判定の内訳](failures.csv) / [全条件](checks.csv)']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (out/'provenance.json').write_text(json.dumps(dict(source_manifest_sha256=sha(SOURCE/'manifest.json'),inputs=inputs),indent=2))
    (out/'verification.json').write_text(json.dumps(dict(passed=True,decisions_checked=400,learner_endpoints_checked=100,
        L4_budget_source_equal_full_states=10,new_training_steps=0,new_physical_steps=0,NN_inference_calls=0,seconds=time.perf_counter()-started),indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'},indent=2))
    print(json.dumps(l4))


if __name__=='__main__':run()
