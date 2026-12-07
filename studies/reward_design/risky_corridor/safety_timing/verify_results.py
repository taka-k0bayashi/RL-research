"""Verify physical inputs, exact source weights, deltas and all experience counters."""
import argparse,json
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha,actor
ROOT=Path(__file__).resolve().parents[4]


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config'];mode=run['mode']
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    assert run['actual_device']=='cuda:0' and run['allocated_bytes']>0
    result=dict(complete=True,actual_device='cuda:0',mode=mode,conditions=0)
    if mode in ['train','pilot']:
        records=json.loads((folder/'conditions.json').read_text());assert {r['seed'] for r in records}==set(cfg['seeds'])
        for r in records:
            tag=f"seed{r['seed']}";startup=json.loads((folder/f'startup-{tag}.json').read_text())
            assert startup['actual_device']=='cuda:0' and startup['cuda_allocated_bytes']>0
            assert startup['actor_optimizer_states']==startup['critic_optimizer_states']==0
            initial=folder/f'checkpoints/{tag}-post0.npz';final=ROOT/r['final_checkpoint']
            assert sha(final)==r['final_sha256']
            if r['source']:
                source=ROOT/r['source']['checkpoint'];assert sha(source)==r['source']['sha256']
                with np.load(source,allow_pickle=False) as a,np.load(initial,allow_pickle=False) as b:
                    assert a.files==b.files
                    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
            ds=rows(folder/f'diagnostics-{tag}.csv') if r['post_updates'] else []
            assert len(ds)==r['post_updates']
            if ds:
                vectors=np.load(folder/f'vectors-{tag}.npz',allow_pickle=False)
                d=vectors['deltas'].astype(np.float64);g=vectors['gradients'].astype(np.float64)
                assert np.isfinite(d).all() and np.isfinite(g).all()
                np.testing.assert_allclose(d.sum(0),actor(final).astype(np.float64)-actor(initial).astype(np.float64),atol=3e-6,rtol=1e-5)
                for i,v in enumerate(ds):
                    np.testing.assert_allclose(g[i,0]@d[i],float(v['goal_dot_delta']),atol=1e-6,rtol=1e-4)
                    np.testing.assert_allclose(g[i,1]@d[i],float(v['cost_dot_delta']),atol=1e-6,rtol=1e-4)
                    cpo=r['kind'] not in ['R0','P10'] and not(r['kind']=='staged_bicycle' and int(v['post_step'])<=r['pretraining'])
                    if cpo:
                        assert float(v['accepted_kl'])<=cfg['kl_limit']+1e-8
                        if not int(v['accepted']):assert np.linalg.norm(d[i])<1e-12
                        if r['budget']==0:assert int(v['candidate_episodes'])==0
            for key,field in [('main_executed_steps','main_steps'),('main_failures','main_failures'),('candidate_episodes','candidate_episodes'),
                              ('candidate_executed_steps','candidate_executed_steps'),('candidate_failures','candidate_failures')]:
                assert r[key]==sum(int(float(v[field])) for v in ds)
            ev=rows(folder/f'evaluation-{tag}.csv')
            assert all(int(v['episodes'])==cfg['evaluation_environments'] for v in ev)
            assert {(int(v['post_step']),float(v['noise'])) for v in ev if int(v['post_step'])==r['post_updates']}=={(r['post_updates'],0.),(r['post_updates'],1.)}
            assert r['audit_episodes']==sum(int(v['episodes']) for v in ev)
            if r['kind']=='curriculum':
                controller=rows(folder/f'controller-{tag}.csv')
                assert all(.05-1e-8<=float(v['training_constraint'])<=.9+1e-8 for v in controller)
                assert r['controller_episodes']==sum(int(v['episodes']) for v in controller)
            if r['kind']=='staged_bicycle' and r['pretraining']<r['post_updates']:
                assert r['switch_reset']['actor_states']==r['switch_reset']['critic_states']==0
                assert r['switch_reset']['model_change']==0
        result.update(conditions=len(records),deltas_verified=True,experience_verified=True)
    if mode=='prefixes':
        assert len(rows(folder/'audits.csv'))==len(cfg['seeds'])*7*2
        assert len(rows(folder/'decisions.csv'))==len(cfg['seeds'])*7*2
        sources=json.loads((folder/'prefix_inputs.json').read_text());assert len(sources)==len(cfg['seeds'])*7
        for r in sources:assert sha(ROOT/r['checkpoint'])==r['sha256']
        result['prefixes']=len(sources)
    if mode=='feasibility':
        assert len(rows(folder/'feasibility.csv'))==4*len(cfg['seeds'])
        result['feasible']=json.loads((folder/'admission.json').read_text())['feasible']
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.input)))
