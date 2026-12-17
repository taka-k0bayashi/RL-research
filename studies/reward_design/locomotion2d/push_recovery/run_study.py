"""Run B2, analyze all outputs and verify before declaring completion."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .measure import run as measure
from .windows import analyze_windows


def worker(method,seed,folder):
    result=measure(method,seed,folder)
    rows,thresholds=analyze_windows(Path(folder),method,seed)
    (Path(folder)/'windows.json').write_text(json.dumps(dict(rows=rows,thresholds=thresholds),indent=2,allow_nan=False))
    return {k:result[k] for k in ['method','seed','seconds','physical_steps','baseline_replay_steps','push_steps']}


def run(raw,workers=4):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False)
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),workers=workers,
        device_name=torch.cuda.get_device_name(0),allocated_bytes=torch.cuda.memory_allocated())))
    del probe;torch.cuda.empty_cache()
    started=time.perf_counter();records=[]
    tasks=[(m,s,raw/'paths'/f'{m}-seed{s}') for s in range(100,110) for m in ['H0','K0','K1','J0','J1','J2','J3']]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,*t):t for t in tasks}
        for future in as_completed(futures):
            try:records.append(future.result())
            except BaseException as error:
                (raw/'failure.json').write_text(json.dumps(dict(task=str(futures[future]),error=repr(error))));raise
            (raw/'progress.json').write_text(json.dumps(dict(completed=len(records),total=70,records=records)))
            print(f'Completed {len(records)}/70 paired push tasks',flush=True)
    execution=dict(seconds=time.perf_counter()-started,records=records,training_steps=0,
        physical_steps=sum(r['physical_steps'] for r in records),
        baseline_replay_steps=sum(r['baseline_replay_steps'] for r in records),push_steps=sum(r['push_steps'] for r in records))
    (raw/'execution.json').write_text(json.dumps(execution,indent=2))
    from .analyze import analyze
    from .verify import verify
    out=Path(__file__).resolve().parent/'results';analyze(raw,out);proof=verify(raw,out)
    assert proof['passed'];print(json.dumps(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',required=True,type=Path);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();run(args.raw,args.workers)
