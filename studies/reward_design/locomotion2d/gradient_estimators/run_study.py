import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from .experiment import job
from .report import report


def run(raw,workers=4):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);allocation=torch.ones(8,device='cuda');assert allocation.sum().item()==8
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(allocation.device),
        allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),workers=workers)))
    del allocation;torch.cuda.empty_cache();results=[]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks=[pool.submit(job,seed,case,raw/f'seed{seed}-{case}')
                   for seed in [100,103,106] for case in ['flat','rough1','rough3']]
            for future in as_completed(tasks):
                r=future.result();results.append(r)
                (raw/'progress.json').write_text(json.dumps(dict(completed=len(results),total=9,
                    finished=[dict(seed=x['seed'],case=x['case']) for x in results])))
    except BaseException as error:
        (raw/'failure.json').write_text(json.dumps(dict(error=repr(error))));raise
    (raw/'execution.json').write_text(json.dumps(dict(jobs=9,seconds=time.perf_counter()-started,
        workers=workers,actual_device='cuda:0',critic_updates=sum(r['fit']['updates'] for r in results),
        new_actor_updates=0,new_physical_steps=0),indent=2))
    proof=report(raw,Path(__file__).resolve().parent/'results');assert proof['passed']
    print(json.dumps(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);a=parser.parse_args();run(a.raw,a.workers)
