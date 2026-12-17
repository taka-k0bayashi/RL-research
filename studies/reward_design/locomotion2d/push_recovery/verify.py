"""Check frozen inputs, all replay prefixes, measured impulses and derived endpoints."""
import json
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.purpose_controls.analyze import read
from studies.reward_design.locomotion2d.terrain_robustness.window_recovery import definitions
from .measure import ROOT,sha,endpoint,baseline_source
from .windows import analyze_windows


def verify(raw,out):
    raw,out=Path(raw),Path(out);assert definitions()['passed']
    provenance=json.loads((out/'provenance.json').read_text());assert len(provenance['paths'])==70
    steps=0;baseline_steps=0;episodes=0;pushes=0;impulse_count=0
    for entry in provenance['paths']:
        folder=ROOT/entry['path'];assert sha(folder/'result.json')==entry['result_sha256'] and sha(folder/'windows.json')==entry['window_sha256']
        result=json.loads((folder/'result.json').read_text());startup=json.loads((folder/'startup.json').read_text())
        assert result['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and result['inference_calls']>0
        assert result['training_steps']==0 and result['max_replay_error']==0 and result['episodes']==16 and len(result['rows'])==48
        assert sha(ROOT/result['checkpoint'])==entry['checkpoint_sha256']==result['checkpoint_sha256']
        source,meta=baseline_source(result['method'],result['seed'])
        assert result['reset_seed']==meta['reset_seed'] and result['epsilon_seed']==meta['epsilon_seed'] and result['epsilon_draw_shape']==[32,500,8]
        for path,h in entry['source_traces'].items():assert sha(ROOT/path)==h
        for r in result['rows']:
            branch,ep=r['branch'],r['episode'];path=folder/f'{branch}-ep{ep}.npz'
            assert sha(path)==result['traces'][path.name]
            with np.load(path) as data,np.load(source/f'episode{ep}.npz') as old:
                for key in ['features','action','ends']:
                    assert np.isfinite(data[key]).all()
                    n=len(data[key]) if branch=='baseline' else min(250,len(data[key]))
                    np.testing.assert_array_equal(data[key][:n],old[key][:n])
                if branch=='baseline':assert len(data['features'])==len(old['features'])
                f=data['features'];state=data['state'];assert state.shape==(len(f),8) and np.isfinite(state).all()
                np.testing.assert_array_equal(state[:,1],f[:,6]);np.testing.assert_array_equal(state[:,3],f[:,7])
                observed=endpoint(f,data['ends'])
                for k,v in observed.items():
                    if v is None or isinstance(v,bool):assert r[k]==v
                    else:np.testing.assert_allclose(r[k],v,rtol=1e-12,atol=1e-9)
                assert r['push_applied']==bool(branch!='baseline' and len(f)>250)
                if r['push_applied']:
                    impulse=next(x for x in result['impulses'] if x['branch']==branch and x['episode']==ep)
                    sign=1 if branch=='push_forward' else -1
                    assert impulse['step']==250
                    np.testing.assert_allclose(impulse['impulse'],sign*impulse['mass']*.3,rtol=0,atol=1e-9)
                    assert abs(impulse['momentum_change']-impulse['impulse'])<1e-4
                    assert abs(impulse['COM_delta_velocity']-sign*.3)<1e-5
                    impulse_count+=1
                steps+=len(f);baseline_steps+=len(f)*int(branch=='baseline');episodes+=1;pushes+=int(branch!='baseline')
        # Recompute reference/calibration/test metrics from raw partial states.
        wrows,thresholds=analyze_windows(folder,result['method'],result['seed'])
        window=json.loads((folder/'windows.json').read_text());assert wrows==window['rows'] and thresholds==window['thresholds']
        assert result['physical_steps']==sum(r['length'] for r in result['rows'])
    assert episodes==3360 and pushes==2240
    assert len(read(out/'episodes.csv'))==3360 and len(read(out/'seed_metrics.csv'))==210 and len(read(out/'summary.csv'))==21
    assert len(read(out/'window_episodes.csv'))==3360 and len(read(out/'window_seed_metrics.csv'))==420
    execution=json.loads((raw/'execution.json').read_text())
    assert execution['physical_steps']==steps and execution['baseline_replay_steps']==baseline_steps and execution['push_steps']==steps-baseline_steps
    for r in json.loads((out/'pilot_experience.json').read_text())['records']:assert sha(ROOT/r['path'])==r['sha256']
    proof=dict(passed=True,paths=70,baseline_replay_episodes=1120,push_episodes=pushes,
        physical_steps=steps,baseline_replay_steps=baseline_steps,push_steps=steps-baseline_steps,training_steps=0,
        actual_cuda_inference_verified=True,exact_replay_prefixes_verified=True,actual_impulses_verified=impulse_count,
        all_trace_endpoints_recomputed=episodes,window_outputs_recomputed=70,frozen_checkpoints_verified=70,
        B3_executed=False,C_executed=False)
    (out/'verification.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'},indent=2))
    return proof
