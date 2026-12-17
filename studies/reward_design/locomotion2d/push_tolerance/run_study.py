"""Deterministic stage first, stochastic stage second; persist verified results."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .measure import run as measure


def worker(method,seed,actor,folder):
    r=measure(method,seed,actor,folder,4)
    return {k:r[k] for k in ['method','seed','actor','seconds','physical_steps','prefix_generation_steps','unique_episodes']}


def run(raw,workers=4):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False)
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),workers=workers,
        device_name=torch.cuda.get_device_name(0),allocated_bytes=torch.cuda.memory_allocated())))
    del probe;torch.cuda.empty_cache();records=[];started=time.perf_counter()
    for actor in ['deterministic','learned']:
        tasks=[(m,s,actor,raw/'paths'/f'{m}-seed{s}-{actor}') for s in range(100,110) for m in ['H0','K0','K1','J0','J1','J2','J3']]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(worker,*t):t for t in tasks}
            for future in as_completed(futures):
                try:records.append(future.result())
                except BaseException as error:
                    (raw/'failure.json').write_text(json.dumps(dict(task=str(futures[future]),error=repr(error))));raise
                (raw/'progress.json').write_text(json.dumps(dict(completed=len(records),total=140,actor=actor,records=records)))
                print(f'Completed {len(records)}/140 tolerance tasks',flush=True)
    execution=dict(records=records,seconds=time.perf_counter()-started,training_steps=0,
        physical_steps=sum(r['physical_steps'] for r in records),prefix_generation_steps=sum(r['prefix_generation_steps'] for r in records),
        unique_episodes=sum(r['unique_episodes'] for r in records))
    (raw/'execution.json').write_text(json.dumps(execution,indent=2))
    from .analyze import analyze
    from .verify import verify
    out=Path(__file__).resolve().parent/'results';analyze(raw,out);proof=verify(raw,out)
    assert proof['passed'];print(json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();run(a.raw,a.workers)
