"""Self-trajectory window return with disjoint reference/calibration/test episodes."""
import numpy as np
from studies.reward_design.locomotion2d.terrain_robustness.window_recovery import windows,distance,LENGTHS
from .measure import BRANCHES


def analyze_windows(folder,method,seed):
    baseline=[];full=[]
    for ep in range(16):
        with np.load(folder/f'baseline-ep{ep}.npz') as data:
            baseline.append(data['state'].copy());full.append(len(data['state'])==500 and not data['ends'][-1,0])
    rows=[];thresholds=[]
    for length in LENGTHS:
        refs=[ep for ep in range(4) if full[ep]];cal=[ep for ep in range(4,8) if full[ep]]
        bank=np.concatenate([windows(baseline[ep][100:250],length) for ep in refs]) if refs else None
        scores=np.concatenate([distance(windows(baseline[ep][250:],length),bank) for ep in cal]) if refs and cal else np.empty(0)
        threshold=float(np.quantile(scores,.95)) if len(scores) else None
        thresholds.append(dict(method=method,seed=seed,length=length,threshold=threshold,reference_episodes=refs,calibration_episodes=cal,calibration_windows=len(scores)))
        for ep in range(8,16):
            for branch in BRANCHES:
                with np.load(folder/f'{branch}-ep{ep}.npz') as data:
                    state=data['state'];fall=bool(data['ends'][-1,0])
                query=windows(state[250:],length);assessable=threshold is not None and len(query)>0
                d=distance(query,bank) if assessable else np.empty(0);found=None
                if assessable:
                    for end in range(50,min(len(d)+1,400-250-length+2)):
                        if np.all(d[end-50:end]<=threshold):found=(end-1+length)*.02;break
                recovered=bool(found is not None and len(state)==500 and not fall) if assessable else None
                rows.append(dict(method=method,seed=seed,length=length,episode=ep,branch=branch,assessable=assessable,
                    recovered=recovered,recovery_seconds=found if recovered else None,fall=fall,
                    mean_distance=float(d.mean()) if len(d) else None))
    return rows,thresholds
