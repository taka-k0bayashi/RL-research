"""Verify effective reward, exact inheritance, matched geometry and final outputs."""
import json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.terrain_energy.verify_main import equal
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha,entry
from studies.reward_design.locomotion2d.terrain_robustness.measure import source
from .analyze import read,OLD


def verify(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve()
    proof=json.loads((out/'completion.json').read_text());assert proof['complete']
    assert proof['new_training_paths']==20 and proof['new_training_steps']==5242880
    paths=audits=audit_steps=0
    for seed in range(100,110):
        parent=ROOT/entry('H0',seed)['checkpoint'];original=torch.load(parent,map_location='cpu',weights_only=True)
        for method,jmethod in [('K0','J0'),('K1','J2')]:
            folder=raw/'paths'/f'{method}-seed{seed}';result=json.loads((folder/'result.json').read_text())
            assert result['method']==method and result['seed']==seed
            assert result['config']['updates']==128 and result['executed_steps']==262144
            assert result['actual_device']=='cuda:0' and result['startup']['allocated_bytes']>0
            assert result['startup']['coefficient']==0. and result['startup']['training_reward']=='speed_tracking_only'
            assert result['startup']['source_sha256']==sha(parent)
            assert len(result['diagnostics'])==128 and all(d['actor_delta_norm']>0 for d in result['diagnostics'])
            initial=torch.load(folder/'step0.pt',map_location='cpu',weights_only=True)
            assert all(equal(initial[k],original[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
            old_folder=ROOT/'runs/locomotion2d-terrain-energy/main/paths'/f'{jmethod}-seed{seed}'
            old=json.loads((old_folder/'result.json').read_text())
            assert result['startup']['terrain_sha256']==old['startup']['terrain_sha256']
            for key in ['environments','rollout_steps','episode_seconds','command','gamma','gae_lambda','learning_rate','epochs','minibatch_size','ppo_clip','entropy']:
                assert result['config'][key]==old['config'][key]
            final=folder/'step128.pt';state=torch.load(final,map_location='cpu',weights_only=True)
            assert state['method']==method and state['updates']==128 and state['controls']['coefficient']==0.
            assert all(torch.isfinite(v).all() for v in state['policy'].values())
            paths+=1
            for cm in [0,1,2,3,5]:
                af=raw/'audits'/f'{method}-seed{seed}-cm{cm}';data=json.loads((af/'result.json').read_text())
                if cm in [0,1]:
                    _,ref=source('H0',seed,'flat' if cm==0 else 'rough')
                else:
                    ref=json.loads((ROOT/f'runs/locomotion2d-robustness-mechanism/main/terrain/H0-seed{seed}-cm{cm}/result.json').read_text())
                assert data['actual_device']=='cuda:0' and data['checkpoint_sha256']==sha(final)
                assert data['reset_seed']==ref['reset_seed'] and data['epsilon_seed']==ref['epsilon_seed']
                assert data['terrain_sha256']==ref['terrain_sha256'][:16] and data['epsilon_draw_shape']==[32,500,8]
                assert len(data['rows'])==16 and len(data['traces'])==16
                assert data['physical_steps']==sum(r['length'] for r in data['rows'])
                for name,digest in data['traces'].items():
                    assert sha(af/name)==digest
                with np.load(af/'episode0.npz') as trace:
                    f=trace['features'];r=data['rows'][0]
                    assert r['length']==len(f) and r['fall']==bool(trace['ends'][-1,0])
                    assert r['success']==bool(not r['fall'] and len(f)==500 and f[-1,8]>=5 and np.sqrt(f[:,10].mean())<=.5)
                audits+=1;audit_steps+=data['physical_steps']
    assert paths==20 and audits==100
    assert len(read(out/'episodes.csv'))==5600 and len(read(out/'seed_metrics.csv'))==350
    assert len(read(out/'action_noise_joints.csv'))==560
    kappas=read(out/'saved_J_kappa.csv');assert len(kappas)==100
    assert all(0<=float(r['kappa'])<=1+1e-12 and float(r['reconstruction_error'])<1e-9 for r in kappas)
    provenance=json.loads((out/'provenance.json').read_text())
    assert sha(OLD/'terrain_episodes.csv')==provenance['prior_episodes_sha256']
    assert sha(OLD/'manifest.json')==provenance['prior_study_manifest_sha256']
    for row in provenance['new_audits']:
        assert sha(ROOT/row['result_path'])==row['result_sha256']
    for name,digest in json.loads((out/'manifest.json').read_text()).items():
        assert sha(out/name)==digest
    execution=json.loads((raw/'execution.json').read_text());assert execution['complete'] and execution['audit_steps']==audit_steps
    result=dict(passed=True,new_training_paths=paths,new_training_steps=5242880,new_audits=audits,new_audit_episodes=1600,
        integrated_episodes=5600,seed_metric_rows=350,actual_source_inheritance_verified=20,
        actual_cuda_updates_verified=True,identical_training_settings_verified=True,heldout_geometry_noise_pairing_verified=True,
        audit_steps=audit_steps,saved_J_kappa_bounds_and_identity_verified=True,experiment_B_executed=False,experiment_C_executed=False)
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'},indent=2));return result
