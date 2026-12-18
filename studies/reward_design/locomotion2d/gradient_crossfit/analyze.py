import json,time
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.multiterrain_ablation.learner import create,snapshot,load,full_equal
from studies.reward_design.locomotion2d.multiterrain_ablation.gradient_diagnostics import gradient
from studies.reward_design.locomotion2d.multiterrain_ablation.analyze import write_csv
from studies.reward_design.locomotion2d.protected_directions import direction
from studies.reward_design.locomotion2d.protected_directions.settings import PROTECTED,REFERENCE_ROOT
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def run():
    start=time.perf_counter();here=Path(__file__).resolve().parent;out=here/'results';out.mkdir(exist_ok=False)
    raw=ROOT/'runs/locomotion2d-gradient-crossfit';raw.mkdir(exist_ok=False)
    original=ROOT/'runs/locomotion2d-multiterrain-ablation/main/gradient'
    rows=[];replays=[];inputs={};original_damping=direction.FISHER_DAMPING
    def record(path):inputs[str(path.relative_to(ROOT))]=sha(path)
    try:
        for seed in [100,103,106]:
            folder=original/f'seed{seed}';old=read(folder/'result.json');record(folder/'result.json')
            p,opt,cfg,parent=create(seed);record(parent);assert sha(parent)==old['source_sha256']
            anchor=snapshot(p,opt);scores={};values={};samples={};refs={}
            for panel in [0,1]:
                for case in PROTECTED:
                    bank=folder/f'panel{panel}'/case;ev=read(bank/'result.json');record(bank/'result.json')
                    scorepath=bank/'scores.npz';record(scorepath)
                    expected=next(x['sha256'] for x in old['score_files'] if ROOT/x['path']==scorepath)
                    assert sha(scorepath)==expected
                    with np.load(scorepath) as a:scores[panel,case]=a['scores']
                    assert scores[panel,case].shape[0]==256
                    for metric in ['goal','fall','work']:
                        values[panel,case,metric]=[r['goal_fraction' if metric=='goal' else metric] for r in ev['rows']]
                    if panel==0:
                        traces=[]
                        for i in range(16):
                            trace=bank/f'episode{i}.npz';record(trace);assert sha(trace)==ev['traces'][trace.name]
                            with np.load(trace) as a:traces.append({k:a[k] for k in a.files})
                        selected=ev['rows'][:16]
                        small=dict(ev,rows=selected,goal_fraction=float(np.mean(values[0,case,'goal'][:16])),
                            fall=float(np.mean(values[0,case,'fall'][:16])))
                        samples[case]=(small,traces)
                        refpath=ROOT/REFERENCE_ROOT/f'seed{seed}/block1'/case/'result.json'
                        record(refpath);refs[case]=read(refpath)
            for damping in [.01,.1,1.]:
                load(p,opt,anchor);direction.FISHER_DAMPING=damping
                before=direction.flatten(direction.actor_parameters(p)).detach().clone()
                info=direction.propose(p,samples,refs)
                delta=(direction.flatten(direction.actor_parameters(p)).detach()-before).cpu().numpy().astype(float)
                old_proposal=next(r for r in old['proposals'] if r['damping']==damping)
                assert info['status']==old_proposal['status']
                assert abs(info['actor_delta_norm']-old_proposal['actor_delta_norm'])<=1e-5
                assert abs(info['actual_kl']-old_proposal['actual_kl'])<=1e-5
                updatefile=raw/f'seed{seed}-damping{damping}.npz';np.savez_compressed(updatefile,delta=delta)
                max_error=0.
                for case in PROTECTED:
                    for metric in ['goal','fall','work']:
                        old_prediction=next(r for r in old['predictions'] if r['damping']==damping and r['case']==case and r['metric']==metric)
                        prediction_a=float(gradient(scores[0,case],values[0,case,metric],16)@delta)
                        error=abs(prediction_a-old_prediction['predicted']);max_error=max(max_error,error)
                        assert error<=.02+2e-4*abs(old_prediction['predicted']), (seed,damping,case,metric,error)
                        for n in [16,64,256]:
                            prediction_b=float(gradient(scores[1,case],values[1,case,metric],n)@delta)
                            observed=old_prediction['observed']
                            rows.append(dict(seed=seed,damping=damping,case=case,metric=metric,B_episodes=n,
                                A_prediction=prediction_a,B_prediction=prediction_b,observed=observed,
                                A_minus_B=prediction_a-prediction_b,B_minus_observed=prediction_b-observed,
                                A_minus_observed=prediction_a-observed))
                replays.append(dict(seed=seed,damping=damping,update=str(updatefile.relative_to(ROOT)),sha256=sha(updatefile),
                    actor_delta_norm=info['actor_delta_norm'],actual_kl=info['actual_kl'],max_historical_prediction_error=max_error))
            load(p,opt,anchor);assert full_equal(anchor,snapshot(p,opt))
    finally:direction.FISHER_DAMPING=original_damping
    assert len(rows)==243 and len(replays)==9
    for r in rows:assert all(np.isfinite(v) for v in r.values() if isinstance(v,(float,int)))
    summary=[]
    for case in PROTECTED:
        for metric in ['goal','fall','work']:
            for n in [16,64,256]:
                for damping in [.01,.1,1.]:
                    selected=[r for r in rows if r['case']==case and r['metric']==metric and r['B_episodes']==n and r['damping']==damping]
                    assert len(selected)==3
                    summary.append(dict(case=case,metric=metric,B_episodes=n,damping=damping,
                        **{key:float(np.mean([r[key] for r in selected])) for key in ['A_prediction','B_prediction','observed','A_minus_B','B_minus_observed']}))
    write_csv(out/'predictions.csv',rows);write_csv(out/'summary.csv',summary);write_csv(out/'replay_checks.csv',replays)
    (out/'provenance.json').write_text(json.dumps(dict(inputs=inputs,replay_code_sha256=sha(Path(__file__))),indent=2))
    text=['# 独立勾配による歴史的M5候補の改善予測','',
        '既存3seed・9候補を保存済み軌跡からCUDA上で再構成し、当時の更新ノルム・KL・予測値と照合した。新規学習・物理実行はない。',
        'Aは候補方向を選んだ16軌跡、Bは未使用の独立銀行の16/64/256prefix。Bを方向選択に利用していない。',
        '差A−Bは推定と方向選択の影響を調べる記述量。B−実測にもBの推定誤差、有限更新の非線形性、独立評価の誤差が含まれ、非線形性だけを識別しない。',
        '同じseedの減衰候補やprefixは独立反復ではない。平均は3seedの記述統計で、選択バイアスの因果的な寄与率を推定しない。','',
        '|平地・総仕事|B軌跡数|A予測J|B予測J|実測J|','|---|---:|---:|---:|---:|']
    for row in summary:
        if row['case']=='flat' and row['metric']=='work':
            text.append(f"|減衰{row['damping']}|{row['B_episodes']}|{row['A_prediction']:.1f}|{row['B_prediction']:.1f}|{row['observed']:.1f}|")
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    proof=dict(passed=True,reconstructed_proposals=9,prediction_rows=243,new_training_steps=0,new_physical_steps=0,
        actual_device='cuda:0',seconds=time.perf_counter()-start,historical_norm_KL_tolerance=1e-5,
        prediction_tolerance='0.02 + 0.0002*abs(old_prediction)',source_states_restored=True)
    (out/'verification.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))


if __name__=='__main__':run()
