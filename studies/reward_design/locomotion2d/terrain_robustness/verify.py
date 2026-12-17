"""Substantive input, replay-identity, episode, threshold-split and output checks."""
import csv,json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from .measure import METHODS,source
from .window_recovery import definitions


def csv_rows(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def verify(raw,out):
    raw,out=Path(raw).resolve(),Path(out).resolve()
    proof=json.loads((out/'completion.json').read_text())
    assert proof['complete'] and proof['new_training_steps']==0
    assert proof['terrain_episodes']==4000 and proof['window_thresholds']==120 and proof['window_episode_rows']==2880
    terrain_count=joint_count=window_count=0;new_steps=0;max_error=0.
    for seed in range(100,110):
        for method in METHODS:
            _,original=source(method,seed)
            for cm in [2,3,5]:
                folder=raw/'terrain'/f'{method}-seed{seed}-cm{cm}'
                result=json.loads((folder/'result.json').read_text());startup=json.loads((folder/'startup.json').read_text())
                assert result['actual_device']=='cuda:0' and startup['allocated_bytes']>0
                assert result['checkpoint_sha256']==original['checkpoint_sha256']
                assert result['reset_seed']==original['reset_seed'] and result['epsilon_seed']==original['epsilon_seed']
                assert result['epsilon_draw_shape']==[32,500,8] and len(result['rows'])==16
                assert startup['shape_types']==['b2ChainShape'] and 0<startup['max_height']<=cm/100+1e-9
                for name,digest in result['traces'].items():
                    assert sha(folder/name)==digest
                row=result['rows'][0]
                with np.load(folder/'episode0.npz') as data:
                    f=data['features'];assert np.isfinite(f).all()
                    assert row['length']==len(f) and row['fall']==bool(data['ends'][-1,0])
                    assert row['success']==bool(not row['fall'] and len(f)==500 and f[-1,8]>=5 and np.sqrt(f[:,10].mean())<=.5)
                new_steps+=result['physical_steps'];terrain_count+=1
            folder=raw/'joint'/f'{method}-seed{seed}'
            result=json.loads((folder/'result.json').read_text())
            assert len(result['rows'])==16 and result['max_replay_error']==0.
            assert len(result['joint_names'])==8 and len(result['effort_limits'])==8
            assert result['max_work_identity_error']<1e-9 and result['max_torque_identity_error']<1e-9
            max_error=max(max_error,result['max_replay_error'])
            for name,digest in result['traces'].items():
                assert sha(folder/name)==digest
            with np.load(folder/'episode0.npz') as data:
                a=data['joints'];f=data['features']
                np.testing.assert_allclose((a[:,:,0,:]**2).sum(axis=(1,2))*.005,f[:,0],rtol=1e-12,atol=1e-9)
                np.testing.assert_allclose((abs(a[:,:,0,:]*a[:,:,1,:])+abs(a[:,:,0,:]*a[:,:,2,:])).sum(axis=(1,2))*.0025,f[:,1],rtol=1e-12,atol=1e-9)
            new_steps+=result['physical_steps'];joint_count+=1
        for i in range(6):
            result=json.loads((raw/'window'/f'H{i}-seed{seed}/result.json').read_text())
            assert result['reference_episode_ids']==[0,1,2,3]
            assert result['calibration_episode_ids']==[4,5,6,7]
            assert result['heldout_episode_ids']==list(range(8,16))
            assert len(result['thresholds'])==2 and len(result['rows'])==48
            assert all(r['episode'] in range(8,16) for r in result['rows'])
            for threshold in result['thresholds']:
                assert set(threshold['reference_episodes'])<=set(range(4))
                assert set(threshold['calibration_episodes'])<=set(range(4,8))
                assert threshold['threshold'] is None or threshold['threshold']>=0
            window_count+=1
    assert terrain_count==150 and joint_count==50 and window_count==60
    for name,digest in json.loads((out/'manifest.json').read_text()).items():
        assert sha(out/name)==digest
    assert len(csv_rows(out/'terrain_seed_metrics.csv'))==250
    assert len(csv_rows(out/'motor_seed_metrics.csv'))==100
    assert len(csv_rows(out/'window_seed_metrics.csv'))==360
    execution=json.loads((raw/'execution.json').read_text());assert execution['complete'] and new_steps==execution['physical_steps']
    for item in json.loads((out/'provenance.json').read_text())['inputs']:
        if 'result_path' in item:
            assert sha(ROOT/item['result_path'])==item['result_sha256']
    result=dict(passed=True,terrain_conditions=150,joint_conditions=50,window_conditions=60,
        total_terrain_episodes=4000,new_terrain_episodes=2400,joint_replay_episodes=800,
        thresholds=120,heldout_window_rows=2880,calibration_leakage_detected=False,
        max_replay_error=max_error,main_physics_steps=new_steps,new_training_steps=0,definitions=definitions())
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'},indent=2))
    return result
