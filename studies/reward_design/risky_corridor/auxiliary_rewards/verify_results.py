"""Substantive device, source, update, schedule and experience verification."""
import argparse,json
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import ROOT,write
from studies.reward_design.risky_corridor.auxiliary_rewards.learner import weight
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows,actor


def verify(folder):
    run=json.loads((folder/'run.json').read_text());rec=json.loads((folder/'condition.json').read_text());cfg=run['config']
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    startup=json.loads((folder/'startup.json').read_text())
    assert startup['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and startup['parallelism']==128
    assert startup['actor_optimizer_states']==startup['critic_optimizer_states']==0
    ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');assert len(ds)==rec['updates']
    delta=np.load(folder/'deltas.npz',allow_pickle=False)['deltas'].astype(np.float64);assert np.isfinite(delta).all()
    np.testing.assert_allclose(delta.sum(0),actor(folder/f"checkpoints/step{rec['updates']}.npz").astype(np.float64)-actor(folder/'checkpoints/step0.npz').astype(np.float64),atol=4e-6,rtol=1e-4)
    assert sha(folder/f"checkpoints/step{rec['updates']}.npz")==rec['final_sha256']
    assert np.linalg.norm(delta)>0
    assert rec['main_steps']==sum(int(v['main_steps']) for v in ds)
    assert rec['main_failures']==sum(int(v['main_failures']) for v in ds)
    assert rec['candidate_steps']==sum(int(v.get('candidate_executed_steps',0)) for v in ds)
    assert rec['candidate_failures']==sum(int(v.get('candidate_failures',0)) for v in ds)
    assert rec['audit_steps']==sum(int(v['executed_steps']) for v in ev)
    assert rec['audit_failures']==sum(int(v['failure_count']) for v in ev)
    assert all(int(v['episodes'])==cfg['evaluation_environments'] for v in ev)
    assert all(np.isfinite(float(v[k])) for v in ev for k in ['progress','failure','center_deviation'])
    if rec['family']=='auxiliary':
        assert rec['candidate_steps']==0 and not rec['optimizer_resets']
        for v in ds:
            assert float(v['alpha'])==weight(rec['method'],rec['initial_weight'],int(v['step']),cfg)
            assert float(v['auxiliary'])<=0
    else:
        assert rec['seed'] not in range(5)
        if rec['method']=='staged' and rec['updates']>cfg['confirmation_pretraining']:
            assert rec['optimizer_resets']==[dict(step=cfg['confirmation_pretraining']+1,actor_states=0,critic_states=0,model_change=0.)]
        for v in ds:
            if rec['method']=='cold' or (rec['method']=='staged' and int(v['step'])>cfg['confirmation_pretraining']):
                assert float(v['accepted_kl'])<=cfg['kl_limit']+1e-8
    return dict(complete=True,actual_device='cuda:0',updates=rec['updates'],deltas_verified=True,experience_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.input)))
