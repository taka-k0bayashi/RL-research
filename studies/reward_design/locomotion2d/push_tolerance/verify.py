"""Recompute every curve endpoint and verify every shared prefix and impulse."""
import json
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.purpose_controls.analyze import read
from .measure import ROOT,sha,endpoint,STRENGTHS,TIMES


def verify(raw,out):
    raw,out=Path(raw),Path(out);provenance=json.loads((out/'provenance.json').read_text())
    assert len(provenance['paths'])==140
    physical=0;prefix_steps=0;unique=0;curve=0;events=0
    for entry in provenance['paths']:
        folder=ROOT/entry['path'];assert sha(folder/'result.json')==entry['sha256']
        result=json.loads((folder/'result.json').read_text());startup=json.loads((folder/'startup.json').read_text())
        assert sha(ROOT/result['checkpoint'])==entry['checkpoint_sha256']==result['checkpoint_sha256']
        assert result['episodes']==4 and len(result['rows'])==72 and result['unique_episodes']==76
        assert result['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and result['inference_calls']>0
        assert result['training_steps']==0 and result['max_replay_error']==0 and result['epsilon_draw_shape']==[32,500,8]
        p=result['action_proof']
        np.testing.assert_allclose(p['action'],np.asarray(p['mean'])+np.asarray(p['scale'])*np.asarray(p['epsilon']),rtol=1e-5,atol=1e-6)
        if result['actor']=='deterministic':assert p['action']==p['mean'] and all(v==0 for v in p['scale'])
        else:
            saved=torch.load(ROOT/result['checkpoint'],map_location='cpu',weights_only=True)
            sigma=saved['policy']['log_std'].cuda().clamp(-3,1).exp().cpu().numpy()
            np.testing.assert_array_equal(p['scale'],sigma)
        generator=torch.Generator(device='cuda').manual_seed(result['epsilon_seed'])
        epsilon=torch.randn((32,500,8),generator=generator,device='cuda')
        np.testing.assert_array_equal(p['epsilon'],epsilon[0,0].cpu().numpy())
        baseline=[];local_steps=0
        for ep in range(4):
            path=folder/f'baseline-ep{ep}.npz';assert sha(path)==result['traces'][path.name]
            with np.load(path) as data:baseline.append({k:data[k].copy() for k in data.files})
            local_steps+=len(baseline[-1]['features']);prefix_steps+=len(baseline[-1]['features']);unique+=1
        combos=set()
        for r in result['rows']:
            assert r['strength'] in STRENGTHS and r['push_seconds'] in TIMES
            combos.add((r['strength'],r['push_seconds'],r['episode']))
            path=folder/r['trace'];assert sha(path)==result['traces'][path.name]
            with np.load(path) as data:
                assert all(np.isfinite(data[k]).all() for k in data.files)
                step=round(r['push_seconds']*50);n=min(step,len(data['features']))
                for key in ['features','action','ends']:np.testing.assert_array_equal(data[key][:n],baseline[r['episode']][key][:n])
                metrics=endpoint(data['features'],data['ends'],step)
                for k,v in metrics.items():
                    if v is None or isinstance(v,bool):assert r[k]==v
                    else:np.testing.assert_allclose(r[k],v,rtol=1e-12,atol=1e-9)
                assert r['push_applied']==bool(len(data['features'])>step and r['strength']!=0)
                if len(data['features'])>step:
                    event=next(x for x in result['impulses'] if (x['strength'],x['push_seconds'],x['episode'])==(r['strength'],r['push_seconds'],r['episode']))
                    assert event['contact_mask']==r['contact_mask'] and 0<=r['contact_mask']<=15
                    assert abs(event['impulse']-event['mass']*r['strength'])<1e-9
                    assert abs(event['momentum_change']-event['impulse'])<2e-4
                    assert abs(event['COM_delta_velocity']-r['strength'])<1e-5;events+=1
                else:assert r['contact_mask'] is None
                local_steps+=len(data['features']);unique+=1;curve+=1
        assert len(combos)==72 and local_steps==result['physical_steps']
        physical+=local_steps
    assert unique==10640 and curve==10080
    assert len(read(out/'episodes.csv'))==10080 and len(read(out/'seed_metrics.csv'))==2520
    assert len(read(out/'summary.csv'))==252 and len(read(out/'time_average_seed_metrics.csv'))==1260
    assert len(read(out/'time_average.csv'))==126
    execution=json.loads((raw/'execution.json').read_text())
    assert [r['actor'] for r in execution['records'][:70]]==['deterministic']*70
    assert [r['actor'] for r in execution['records'][70:]]==['learned']*70
    assert execution['physical_steps']==physical and execution['prefix_generation_steps']==prefix_steps and execution['unique_episodes']==unique
    for r in json.loads((out/'pilot_experience.json').read_text())['records']:assert sha(ROOT/r['path'])==r['sha256']
    proof=dict(passed=True,paths=140,curve_episodes=curve,shared_history_episodes=560,unique_physics_episodes=unique,
        physical_steps=physical,prefix_generation_steps=prefix_steps,training_steps=0,actual_cuda_verified=True,
        deterministic_before_stochastic_verified=True,exact_prefixes_verified=True,actual_impulse_events_verified=events,
        frozen_checkpoints_verified=70,all_curve_endpoints_recomputed=curve,B3_executed=False,L_training_executed=False)
    (out/'verification.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'},indent=2))
    return proof
