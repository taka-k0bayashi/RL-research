"""Verify warm starts, fresh optimizers, whole updates, probes and scope."""
import argparse
import json
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha,actor

ROOT=Path(__file__).resolve().parents[4]
MAIN=['T0','T1','T2','T3','T4','T5','T6','T7','GR','GP']
EXPANDED=['T2','T3','T6','T7','GR','GP']


def kl_gate(folder):
    records=json.loads((folder/'conditions.json').read_text());failed=[]
    for method in ['T2','T3','T6','T7']:
        finals=[]
        for r in records:
            if r['method']==method:
                finals.extend(v for v in rows(folder/r['evaluation_file']) if int(v['post_step'])==60 and float(v['noise'])==1.)
        assert len(finals)==5
        if not all(float(v['progress'])>=35 and int(v['failure_count'])<=.05*int(v['episodes']) for v in finals):failed.append(method)
    return dict(additional_kl_authorized=bool(failed),failed_joint_families=failed,
        rule='expand_if_any_constrained_family_fails_all5seed_progress35_and_point_cost5percent',statistical_guarantee=False)


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config'];mode=run['mode']
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    assert run['actual_device']=='cuda:0' and run['allocated_bytes']>0
    proof=dict(complete=True,actual_device='cuda:0',mode=mode,conditions=0,probe_rows=0)
    if mode in ['primary','kl','pilot']:
        records=json.loads((folder/'conditions.json').read_text())
        methods=EXPANDED if mode=='kl' else MAIN
        limits=cfg['additional_kl'] if mode=='kl' else [.001]
        assert {(r['method'],r['seed'],r['kl_limit']) for r in records}=={(m,s,k) for m in methods for s in cfg['seeds'] for k in limits}
        for r in records:
            tag=r['tag'];source=ROOT/r['source']['checkpoint'];path=ROOT/r['checkpoint']
            assert sha(source)==r['source']['checkpoint_sha256'];assert sha(path)==r['checkpoint_sha256']
            initial=folder/f'checkpoints/{tag}-post0.npz'
            with np.load(source,allow_pickle=False) as a,np.load(initial,allow_pickle=False) as b:
                assert a.files==b.files
                for key in a.files:np.testing.assert_array_equal(a[key],b[key])
            startup=json.loads((folder/f'startup-{tag}.json').read_text())
            assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0
            assert startup['actor_optimizer_states']==startup['critic_optimizer_states']==0
            diagnostics=rows(folder/r['diagnostics_file']);assert len(diagnostics)==cfg['updates']
            vectors=np.load(folder/f'vectors-{tag}.npz',allow_pickle=False)
            delta=vectors['deltas'].astype(np.float64);grad=vectors['gradients'].astype(np.float64)
            proposals=vectors['proposals'].astype(np.float64)
            assert np.isfinite(delta).all() and np.isfinite(grad).all() and np.isfinite(proposals).all()
            np.testing.assert_allclose(delta.sum(0),actor(path).astype(np.float64)-actor(initial).astype(np.float64),atol=3e-6,rtol=1e-5)
            for i,v in enumerate(diagnostics):
                assert int(v['total_updates'])==60+int(v['post_step'])
                np.testing.assert_allclose(grad[i,0]@delta[i],float(v['goal_dot_delta']),atol=1e-6,rtol=1e-4)
                np.testing.assert_allclose(grad[i,1]@delta[i],float(v['cost_dot_delta']),atol=1e-6,rtol=1e-4)
                if r['method'] in ['T3','T7'] and int(v['linear_feasible']):
                    assert grad[i,0]@proposals[i,1]>=-2e-6
                    assert float(v['cost'])+grad[i,1]@proposals[i,1]<=cfg['constraint']+2e-6
                if r['method'] in ['T2','T3','T6','T7','GR','GP']:
                    assert float(v['accepted_kl'])<=r['kl_limit']+1e-8
                    if not int(v['accepted']):assert np.linalg.norm(delta[i])<1e-12
                if r['method'] in ['T2','T3','T6','T7'] and int(v['accepted']):
                    before,after=float(v['candidate_cost_before']),float(v['candidate_cost_after'])
                    assert after<=cfg['constraint']+1e-8 if before<=cfg['constraint'] else after<before
            for key,field in [('main_executed_steps','main_steps'),('main_failures','main_failures'),('candidate_episodes','candidate_episodes'),
                ('candidate_executed_steps','candidate_executed_steps'),('candidate_failures','candidate_failures')]:
                assert r[key]==sum(int(v[field]) for v in diagnostics)
            ev=rows(folder/r['evaluation_file'])
            assert {(int(v['post_step']),float(v['noise'])) for v in ev if int(v['post_step']) in [0,cfg['updates']]}=={(s,n) for s in [0,cfg['updates']] for n in [0.,1.]}
            assert all(int(v['episodes'])==cfg['evaluation_environments'] for v in ev)
        proof.update(conditions=len(records),warm_starts_verified=True,optimizer_resets_verified=True,delta_and_experience_verified=True)
    if mode in ['probes','pilot']:
        ids=json.loads((folder/'checkpoint_inputs.json').read_text());probes=rows(folder/'probes.csv');courses=rows(folder/'probe_courses.csv')
        expected=2 if mode=='pilot' else len(ids)
        assert len(ids)==expected and len(probes)==len(ids)*10 and len(courses)==len(probes)*5
        for rec in ids:assert sha(ROOT/rec['checkpoint'])==rec['checkpoint_sha256']
        keys=['method','origin','seed','kl_limit','phase','body_speed','noise']
        for row in probes:
            group=[v for v in courses if all(v[k]==row[k] for k in keys)]
            assert len(group)==5 and int(row['episodes'])==cfg['probe_episodes']
            for key in ['episodes','failure_count','executed_steps','allocated_steps']:
                assert int(row[key])==sum(int(v[key]) for v in group)
        proof.update(probe_rows=len(probes),probe_checkpoints=len(ids),fixed_speed_verified=True)
    if mode=='historical':
        ids=json.loads((folder/'checkpoint_inputs.json').read_text())
        assert len(ids)==25 and len(rows(folder/'historical_evaluation.csv'))==50
        for rec in ids:assert sha(ROOT/rec['checkpoint'])==rec['sha256']
        proof['historical_policies']=25
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.input)))
