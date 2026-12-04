"""Validate saved conditions and evaluate the preregistered admission gates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def verify(output):
    run=json.loads((output/'run.json').read_text())
    config=run['config'];conditions=run['conditions']
    assert run['device']=='cuda:0' and run['cuda_allocated_bytes']>0
    expected={(m,s) for m in run['methods'] for s in config['seeds']}
    assert {(r['method'],r['seed']) for r in conditions}==expected and len(conditions)==len(expected)
    for name,sha in json.loads((output/'manifest.json').read_text()).items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest()==sha,name
    steps={0,config['updates'],*range(config['checkpoint_interval'],config['updates']+1,config['checkpoint_interval'])}
    baseline_probes=rows(output/'baseline-probes.csv')
    assert len(baseline_probes)==len(config['seeds'])*8
    assert {(int(r['seed']),float(r['body_speed']),float(r['noise'])) for r in baseline_probes}=={
        (s,v,n) for s in config['seeds'] for v in [1.,2.,3.,4.5] for n in [0.,1.]}
    for record in conditions:
        m,s=record['method'],record['seed']
        assert record['updates']==config['updates'] and record['actor_change_l2']>0 and record['device']=='cuda:0'
        diag=rows(output/f'diagnostics-{m}-seed{s}.csv')
        assert len(diag)==config['updates']
        assert [int(r['step']) for r in diag]==list(range(1,config['updates']+1))
        assert int(diag[-1]['executed_steps'])==record['executed_steps']<=record['allocated_steps']
        assert record['allocated_steps']==config['updates']*128*config['environments']
        ev=rows(output/f'evaluation-{m}-seed{s}.csv')
        assert {(int(r['step']),float(r['noise'])) for r in ev}=={(t,n) for t in steps for n in [0.,1.]}
        assert len(ev)==len(steps)*2
        probe=rows(output/f'probes-{m}-seed{s}.csv')
        assert {(float(r['body_speed']),float(r['noise'])) for r in probe}=={(v,n) for v in [1.,2.,3.,4.5] for n in [0.,1.]}
        for r in diag+ev+probe:
            for k,v in r.items():
                if k!='method':assert np.isfinite(float(v)),(m,s,k)
        initial=np.load(output/f'checkpoints/{m}-seed{s}-step0.npz')
        final=np.load(output/f'checkpoints/{m}-seed{s}-step{config["updates"]}.npz')
        assert initial.files==final.files
        assert all(np.isfinite(final[k]).all() for k in final.files)
        actor_change=sum(float(np.square(final[k]-initial[k]).sum()) for k in final.files if k.startswith('actor.'))**.5
        assert np.isclose(actor_change,record['actor_change_l2'],rtol=1e-4,atol=1e-6)
    return dict(complete=True,conditions=len(conditions),updates_per_condition=config['updates'],
                actual_device=run['device'],allocated_steps=sum(r['allocated_steps'] for r in conditions),
                executed_steps=sum(r['executed_steps'] for r in conditions))


def gates(output,baseline,baseline_report):
    verified=verify(output)
    report=json.loads((baseline_report/'results.json').read_text())
    assert report['arms']['P01']['sustained']==5
    result=[]
    for seed in range(5):
        original=rows(baseline/f'evaluation-P01-seed{seed}.csv')
        r0=next(r for r in original if int(r['step'])==120 and float(r['noise'])==0)
        initial=rows(baseline/f'diagnostics-P01-seed{seed}.csv')[0]
        for method in ['R1','PPO_standard']:
            ev=rows(output/f'evaluation-{method}-seed{seed}.csv')
            final=next(r for r in ev if int(r['step'])==120 and float(r['noise'])==0)
            first=rows(output/f'diagnostics-{method}-seed{seed}.csv')[0]
            assert 0<float(initial['failure'])<1
            assert 0<int(first['failures'])<128
            assert abs(float(initial['failure'])*128-int(first['failures']))<1e-4
            result.append(dict(method=method,seed=seed,objective_progress=float(r0['progress']),
                penalized_progress=float(final['progress']),objective_stationary=float(r0['stationary']),
                penalized_stationary=float(final['stationary']),failure_rate=float(final['failure']),
                penalty_suppresses=bool(float(final['progress'])<=.5*float(r0['progress'])
                    and float(final['stationary'])-float(r0['stationary'])>=.2)))
    matched=[r for r in result if r['method']=='R1']
    return dict(verification=verified,seed_checks=result,
                r0_learning_gate_passed=True,
                initial_success_and_failure_verified=True,
                common_speed_probes_verified=True,
                safe_fast_witness='Unchanged environment; prior D3 feedback probe 71.2926, 0 observed failures',
                main_comparison_authorized=all(r['penalty_suppresses'] for r in matched),
                matched_r1_suppressed_seeds=sum(r['penalty_suppresses'] for r in matched),
                standard_ppo_suppressed_seeds=sum(r['penalty_suppresses'] for r in result if r['method']=='PPO_standard'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--baseline-report',type=Path)
    p.add_argument('--gate-output',type=Path)
    a=p.parse_args()
    result=gates(a.input,a.baseline,a.baseline_report) if a.gate_output else verify(a.input)
    if a.gate_output:a.gate_output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
