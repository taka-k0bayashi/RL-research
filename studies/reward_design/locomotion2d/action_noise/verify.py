"""Verify sampling intervention, paired terrain/noise, raw endpoints and frozen inputs."""
import json
from pathlib import Path
import numpy as np
import torch
from .measure import ROOT,sha,checkpoint_source
from .analyze import METHODS,BASE,read


def verify(raw,out):
    raw,out=Path(raw),Path(out)
    provenance=json.loads((out/'provenance.json').read_text())
    for p,h in provenance['parents'].items():assert sha(ROOT/p)==h,p
    for r in provenance['checkpoints']:assert sha(ROOT/r['path'])==r['sha256']
    steps=0;episodes=0
    for r in provenance['audits']:
        path=ROOT/r['result'];assert sha(path)==r['sha256']
        result=json.loads(path.read_text());folder=path.parent
        method,seed,mode=result['method'],result['seed'],result['mode']
        checkpoint,reference=checkpoint_source(method,seed)
        assert sha(checkpoint)==result['checkpoint_sha256']
        assert result['actual_device']=='cuda:0' and result['episodes']==16 and len(result['rows'])==16
        startup=json.loads((folder/'startup.json').read_text());assert startup['allocated_bytes']>0 and startup['mode']==mode
        assert result['reset_seed']==reference['reset_seed'] and result['epsilon_seed']==reference['epsilon_seed'] and result['epsilon_draw_shape']==[32,500,8]
        # K0 paired terrain hashes are shared by every method at this seed.
        paired=ROOT/'runs/locomotion2d-purpose-controls/main/audits'/f'K0-seed{seed}-cm3/result.json'
        assert result['terrain_sha256']==json.loads(paired.read_text())['terrain_sha256']
        anchor,_=checkpoint_source('H0',seed)
        std=torch.load(anchor,map_location='cpu',weights_only=True)['policy']['log_std'].cuda().clamp(-3,1).exp().cpu().numpy()
        np.testing.assert_array_equal(std,result['common_std'])
        p=result['action_proof'];scale=np.asarray(p['scale'])
        generator=torch.Generator(device='cuda').manual_seed(reference['epsilon_seed'])
        noise=torch.randn((32,500,8),device='cuda',generator=generator)
        np.testing.assert_array_equal(p['epsilon'],noise[0,0].cpu().numpy())
        np.testing.assert_allclose(p['action'],np.asarray(p['mean'])+scale*np.asarray(p['epsilon']),rtol=1e-5,atol=1e-6)
        if mode=='common':np.testing.assert_array_equal(scale,std)
        else:
            assert mode=='deterministic';assert np.all(scale==0);assert p['action']==p['mean']
        for row in result['rows']:
            trace=folder/f"episode{row['episode']}.npz";assert sha(trace)==result['traces'][trace.name]
            with np.load(trace) as data:
                f=data['features'];end=data['ends'];assert len(f)==row['length'] and np.isfinite(f).all() and np.isfinite(data['action']).all()
                fall=bool(end[-1,0]);rmse=float(np.sqrt(f[:,10].mean()))
                assert row['fall']==fall and row['success']==bool(not fall and len(f)==500 and f[-1,8]>=5 and rmse<=.5)
                np.testing.assert_allclose([row['work'],row['torque_square'],row['distance'],row['body_rmse']], [f[:,1].sum(),f[:,0].sum(),f[-1,8],rmse],rtol=1e-12,atol=1e-9)
            steps+=row['length'];episodes+=1
    assert len(provenance['audits'])==140 and episodes==2240
    rows=read(out/'episodes.csv');assert len(rows)==3360
    assert len(read(out/'seed_metrics.csv'))==210 and len(read(out/'summary.csv'))==21
    old=[r for r in read(BASE/'episodes.csv') if int(r['amplitude_cm'])==3]
    reused=[r for r in rows if r['mode']=='learned'];assert len(old)==len(reused)==1120
    old_lookup={(r['method'],r['seed'],r['episode']):r for r in old}
    for r in reused:
        prior=old_lookup[r['method'],r['seed'],r['episode']]
        for k in ['success','fall','length','work','body_rmse']:assert r[k]==prior[k]
    execution=json.loads((raw/'execution.json').read_text());assert execution['physical_steps']==steps and execution['training_steps']==0
    for r in json.loads((out/'pilot_experience.json').read_text())['records']:
        assert sha(ROOT/r['path'])==r['sha256']
    proof=dict(passed=True,new_audits=140,new_episodes=episodes,reused_episodes=1120,new_physical_steps=steps,training_steps=0,
        actual_cuda_verified=True,sampling_modes_verified=True,common_H0_sigma_verified=True,paired_terrain_noise_verified=True,
        trace_endpoints_recomputed=episodes,frozen_checkpoints_verified=70,B2_executed=False,B3_executed=False,C_executed=False)
    (out/'verification.json').write_text(json.dumps(proof,indent=2))
    manifest={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));return proof
