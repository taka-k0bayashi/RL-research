"""Bounded process-parallel J comparison with explicit progress and failure records."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
from pathlib import Path

import torch

from .run_experiment import HERE, ROOT, entry, train, sha
from .audit import audit


def worker(task):
    kind, method, seed, raw, updates, episodes = task
    raw = Path(raw).resolve()
    folder = raw/'paths'/f'{method}-seed{seed}'
    if kind == 'train':
        calibration = json.loads((HERE/'calibration.json').read_text())
        training = train(method,seed,folder,calibration,updates=updates)
        checkpoint = folder/f'step{updates}.pt'
    else:
        training = None
        checkpoint = ROOT/entry('H0',seed)['checkpoint']
    audits = [audit(checkpoint,method,seed,rough,
                    raw/'audits'/f"{method}-seed{seed}-{'rough' if rough else 'flat'}",episodes)
              for rough in [False,True]]
    return dict(method=method,seed=seed,training_steps=training['executed_steps'] if training else 0,
        training_seconds=training['seconds'] if training else 0,
        audit_steps=sum(a['physical_steps'] for a in audits),audit_seconds=sum(a['seconds'] for a in audits),
        actual_device=audits[0]['actual_device'])


def run(raw, seeds, updates, episodes, workers):
    raw = Path(raw).resolve()
    raw.mkdir(parents=True,exist_ok=False)
    tasks = [(kind,m,s,str(raw),updates,episodes) for s in seeds
             for kind,m in [('initial','H0'),*[('train',f'J{i}') for i in range(4)]]]
    (raw/'spec.json').write_text(json.dumps(dict(seeds=seeds,updates=updates,episodes=episodes,
        workers=workers,tasks=len(tasks),scope='warm-start only; initial plus final flat/rough independent audits'),indent=2))
    started=time.perf_counter()
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,task):task for task in tasks}
        for future in as_completed(futures):
            try:
                record=future.result()
            except Exception as error:
                (raw/'failure.json').write_text(json.dumps(dict(task=futures[future],error=repr(error)),indent=2))
                raise
            records.append(record)
            progress=dict(completed=len(records),total=len(tasks),seconds=time.perf_counter()-started,
                          records=records)
            (raw/'progress.json').write_text(json.dumps(progress,indent=2))
            print(json.dumps(dict(completed=len(records),total=len(tasks),**record)),flush=True)
    complete=dict(complete=True,paths=sum(r['method']!='H0' for r in records),audits=2*len(records),
                  training_steps=sum(r['training_steps'] for r in records),audit_steps=sum(r['audit_steps'] for r in records),
                  seconds=time.perf_counter()-started,records=records)
    expected=len(seeds)*4
    assert complete['paths']==expected and complete['audits']==len(seeds)*10
    assert complete['training_steps']==expected*updates*2048
    for seed in seeds:
        source=ROOT/entry('H0',seed)['checkpoint']
        for method in ['H0','J0','J1','J2','J3']:
            if method!='H0':
                folder=raw/'paths'/f'{method}-seed{seed}'
                result=json.loads((folder/'result.json').read_text())
                assert not result['cold'] and not result['trial'] and result['config']['updates']==updates
                assert result['startup']['source_sha256']==sha(source)
                assert result['actual_device']=='cuda:0' and result['startup']['allocated_bytes']>0
                assert len(result['diagnostics'])==updates
                assert all(d['actor_delta_norm']>0 for d in result['diagnostics'])
                state=torch.load(folder/f'step{updates}.pt',map_location='cpu',weights_only=True)
                assert state['updates']==updates
                assert all(torch.isfinite(v).all() for v in state['policy'].values())
                checkpoint=folder/f'step{updates}.pt'
            else:
                checkpoint=source
            for terrain in ['flat','rough']:
                folder=raw/'audits'/f'{method}-seed{seed}-{terrain}'
                result=json.loads((folder/'result.json').read_text())
                assert result['actual_device']=='cuda:0' and len(result['rows'])==episodes
                assert result['checkpoint_sha256']==sha(checkpoint)
                assert result['physical_steps']==sum(r['length'] for r in result['rows'])
                for name,digest in result['traces'].items():
                    assert sha(folder/name)==digest
    complete['verified']=True
    complete['audit_episodes']=len(seeds)*10*episodes
    (raw/'completion.json').write_text(json.dumps(complete,indent=2))
    return complete


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(100,110)))
    parser.add_argument('--updates',type=int,default=128)
    parser.add_argument('--episodes',type=int,default=32)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.output,args.seeds,args.updates,args.episodes,args.workers)
