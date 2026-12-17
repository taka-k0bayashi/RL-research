"""One common reference phase per time window, calibrated on separate episodes."""
import json,time
from pathlib import Path
import numpy as np
from studies.reward_design.locomotion2d.gait_landscape.metrics import partial_state,SCALES,distances
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha

SOURCE=ROOT/'runs/locomotion2d-gait-diagnostics/paths'
LENGTHS=[25,50]


def windows(states,length):
    if len(states)<length:
        return np.empty((0,length*8))
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(states/SCALES,length,axis=0)
        .transpose(0,2,1).reshape(-1,length*8))


def distance(query,bank):
    assert len(bank)>0
    if not len(query):
        return np.empty(0)
    squared=np.sum(query*query,axis=1)[:,None]+np.sum(bank*bank,axis=1)[None,:]-2*query@bank.T
    return np.sqrt(np.maximum(0,squared.min(axis=1))/query.shape[1])


def definitions():
    t=np.arange(500);phase=2*np.pi*t/40
    states=np.column_stack([np.sin(phase+i*.37) for i in range(8)])*SCALES
    shifted=np.roll(states,7,axis=0)
    for length in LENGTHS:
        bank=windows(states[100:250],length)
        assert distance(windows(shifted[250:],length),bank).max()<1e-6
        reverse=states[250:][::-1]
        assert distances(reverse,states[100:250]).max()<1e-10
        assert distance(windows(reverse,length),bank).mean()>.1
    return dict(passed=True,common_phase_shift_allowed=True,time_reversal_rejected_despite_identical_state_set=True)


def run(method,seed,out):
    started=time.perf_counter()
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    folder=SOURCE/f'{method}-seed{seed}';meta=json.loads((folder/'result.json').read_text())
    baseline=[];full=[]
    for ep in range(16):
        with np.load(folder/f'baseline-ep{ep}.npz') as data:
            baseline.append(partial_state(data));full.append(len(data['features'])==500 and not data['ends'][-1,0])
    rows=[];thresholds=[]
    for length in LENGTHS:
        references=[i for i in range(4) if full[i]]
        calibration=[i for i in range(4,8) if full[i]]
        bank=np.concatenate([windows(baseline[i][100:250],length) for i in references]) if references else None
        caldist=np.concatenate([distance(windows(baseline[i][250:],length),bank) for i in calibration]) if references and calibration else np.empty(0)
        threshold=float(np.quantile(caldist,.95)) if len(caldist) else None
        thresholds.append(dict(method=method,seed=seed,length=length,threshold=threshold,
            reference_episodes=references,calibration_episodes=calibration,calibration_windows=len(caldist)))
        for episode in range(8,16):
            for branch in ['baseline','push_forward','push_backward']:
                with np.load(folder/f'{branch}-ep{episode}.npz') as data:
                    states=partial_state(data);fall=bool(data['ends'][-1,0])
                old=next(r for r in meta['rows'] if r['branch']==branch and r['episode']==episode)
                query=windows(states[250:],length)
                assessable=threshold is not None and len(query)>0 and (branch=='baseline' or old['push_applied'])
                d=distance(query,bank) if assessable else np.empty(0)
                recovered=None;seconds=None
                if assessable:
                    recovered=False
                    # Each score ends at start+L;50 consecutive scores must end by8s.
                    for end in range(50,min(len(d)+1,400-250-length+2)):
                        if np.all(d[end-50:end]<=threshold):
                            if len(states)==500 and not fall:
                                recovered=True;seconds=(end-1+length)*.02
                            break
                rows.append(dict(method=method,seed=seed,episode=episode,branch=branch,length=length,
                    assessable=assessable,recovered=recovered,recovery_seconds=seconds,fall=fall,
                    push_applied=old['push_applied'],old_recovered=old['recovered'],
                    mean_window_distance=float(d.mean()) if len(d) else None,
                    within_threshold_fraction=float(np.mean(d<=threshold)) if len(d) else None))
    result=dict(method=method,seed=seed,rows=rows,thresholds=thresholds,seconds=time.perf_counter()-started,
        reference_episode_ids=list(range(4)),calibration_episode_ids=list(range(4,8)),heldout_episode_ids=list(range(8,16)),
        new_physics_steps=0,new_training_steps=0,source_result_sha256=sha(folder/'result.json'),source_traces=meta['traces'])
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
