"""Frozen-policy B1 audits; finish analysis and verification on process exit."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import torch
from .measure import audit


def run(raw,workers=4):
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available():raise RuntimeError('CUDA inference required')
    torch.set_num_threads(1)
    probe=torch.ones(8,device='cuda');assert (probe*2).sum().item()==16
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),workers=workers)))
    del probe;torch.cuda.empty_cache()
    tasks=[(m,s,mode,raw/'audits'/f'{m}-seed{s}-{mode}',16)
        for s in range(100,110) for m in ['H0','K0','K1','J0','J1','J2','J3'] for mode in ['deterministic','common']]
    started=time.perf_counter();records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(audit,*t):t for t in tasks}
        for future in as_completed(futures):
            try:result=future.result()
            except BaseException as error:
                (raw/'failure.json').write_text(json.dumps(dict(task=str(futures[future]),error=repr(error))));raise
            records.append({k:result[k] for k in ['method','seed','mode','physical_steps','seconds']})
            (raw/'progress.json').write_text(json.dumps(dict(completed=len(records),total=len(tasks),records=records)))
            print(f'Completed {len(records)}/{len(tasks)} audits',flush=True)
    execution=dict(records=records,seconds=time.perf_counter()-started,physical_steps=sum(r['physical_steps'] for r in records),training_steps=0)
    (raw/'execution.json').write_text(json.dumps(execution,indent=2))
    from .analyze import analyze
    from .verify import verify
    out=Path(__file__).resolve().parent/'results'
    analyze(raw,out);proof=verify(raw,out)
    assert proof['passed'];print(json.dumps(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();run(args.raw,args.workers)
