"""Substantive trace, physical-accounting and measurement-definition checks."""
import json
import numpy as np
from .measure import gait_metrics
from .run_diagnostics import sha,recovery


def check_definitions():
    t=np.arange(2000)*.005;front=(np.arange(2000)%100)<50
    contacts=np.array([front,~front,~front,front]).T
    body=np.zeros((2000,5));body[:,0]=t;body[:,1]=.6;body[:,2]=1.
    data=dict(contacts=contacts.reshape(500,4,4),body=body.reshape(500,4,5),
              footx=np.repeat(t[:,None],4,axis=1).reshape(500,4,4),
              normal=contacts.reshape(500,4,4).astype(float),slip=np.zeros((500,4,4)))
    summary,feet=gait_metrics(data)
    assert summary['corr_front_lr']==summary['corr_rear_lr']==-1.
    assert abs(summary['cycle_hz']-2.)<1e-12 and abs(summary['stride_length']-.5)<1e-12
    assert all(r['duty_factor']==.5 for r in feet) and summary['all_air']==0.
    zero=np.zeros((500,12));assert recovery(zero,zero)['recovered']
    changed=zero.copy();changed[250:,6]=1.;assert not recovery(zero,changed)['recovered']
    assert not recovery(zero,zero[:250])['recovery_assessable']
    assert not recovery(zero[:300],zero)['recovery_assessable']
    return dict(passed=True,known_contact_frequency_hz=2.,known_stride_m=.5,recovery_boundaries_verified=True)


def verify_path(folder):
    r=json.loads((folder/'result.json').read_text())
    assert r['actual_device']=='cuda:0' and r['allocated_bytes']>0 and r['inference_calls']>0
    assert r['episodes']==16 and len(r['rows'])==48 and r['max_replay_error']==0.
    assert set(r['branches'])=={'baseline','push_forward','push_backward'}
    assert len(r['traces'])==48
    steps=0
    for row in r['rows']:
        name=f"{row['branch']}-ep{row['episode']}.npz";path=folder/name
        assert sha(path)==r['traces'][name]
        with np.load(path) as data:
            n=len(data['features']);assert n==row['steps'] and 0<n<=500;steps+=n
            for key,last in [('contacts',4),('normal',4),('tangent',4),('slip',4),('footx',4),('body',5)]:
                assert data[key].shape==(n,4,last) and np.isfinite(data[key]).all()
            assert data['action'].shape==(n,8) and np.isfinite(data['action']).all()
            assert data['ends'][-1].any() and bool(data['ends'][-1,0])==row['fall']
            assert abs(data['features'][:,1].sum()-row['work'])<1e-7
            assert abs(data['features'][:,0].sum()-row['torque_square'])<1e-7
            if row['branch']!='baseline':assert row['push_applied']==(n>250)
            assert not row['recovered'] or (row['recovery_assessable'] and not row['fall'] and n==500)
    assert steps==r['physical_steps']
    return dict(passed=True,method=r['method'],seed=r['seed'],physical_steps=steps,episodes=48,max_replay_error=0.)
