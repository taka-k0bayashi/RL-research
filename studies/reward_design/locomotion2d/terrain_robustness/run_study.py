"""One bounded batch, then analysis and verification; no periodic progress polling."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import torch
from rl_lab.algorithms.locomotion_ppo import Policy
from .measure import audit,replay,METHODS
from .window_recovery import run as recovery,definitions


def worker(task):
    kind,method,seed,value,out,episodes=task
    if kind=='terrain':
        r=audit(method,seed,value,out,episodes)
    elif kind=='joint':
        r=replay(method,seed,out,episodes)
    else:
        r=recovery(method,seed,out)
    return dict(kind=kind,method=method,seed=seed,amplitude=value,seconds=r.get('seconds',0),
                physical_steps=r.get('physical_steps',0))


def run(raw,workers=4):
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False)
    assert definitions()['passed']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA policy inference required; no CPU fallback')
    torch.set_num_threads(1)
    probe=Policy(30,8).cuda()
    with torch.no_grad():
        output=probe.distribution(probe.normalize(torch.zeros((1,30),device='cuda')))
        assert torch.isfinite(output.loc).all()
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(next(probe.parameters()).device),
        device_name=torch.cuda.get_device_name(0),allocated_bytes=torch.cuda.memory_allocated(),
        actual_cuda_inference_verified=True,workers=workers,new_training_steps=0),indent=2))
    del probe,output
    torch.cuda.empty_cache()
    tasks=[]
    for seed in range(100,110):
        for method in METHODS:
            for cm in [2,3,5]:
                tasks.append(('terrain',method,seed,cm/100,str(raw/'terrain'/f'{method}-seed{seed}-cm{cm}'),16))
            tasks.append(('joint',method,seed,None,str(raw/'joint'/f'{method}-seed{seed}'),16))
        for i in range(6):
            method=f'H{i}'
            tasks.append(('window',method,seed,None,str(raw/'window'/f'{method}-seed{seed}'),0))
    spec=dict(seeds=list(range(100,110)),methods=METHODS,amplitudes=[0,.01,.02,.03,.05],
        episodes=16,terrain_conditions=150,joint_conditions=50,window_conditions=60,
        workers=workers,new_training_steps=0)
    (raw/'spec.json').write_text(json.dumps(spec,indent=2))
    started=time.perf_counter();records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,t):t for t in tasks}
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except BaseException as error:
                (raw/'failure.json').write_text(json.dumps(dict(task=futures[future],error=repr(error)),indent=2))
                raise
            (raw/'progress.json').write_text(json.dumps(dict(completed=len(records),total=len(tasks),
                seconds=time.perf_counter()-started,records=records),indent=2))
            print(f'Finished {len(records)}/{len(tasks)}',flush=True)
    (raw/'execution.json').write_text(json.dumps(dict(complete=True,records=records,
        physical_steps=sum(r['physical_steps'] for r in records),seconds=time.perf_counter()-started),indent=2))
    from .analyze import analyze
    from .verify import verify
    out=Path(__file__).resolve().parent/'results'
    analyze(raw,out)
    proof=verify(raw,out)
    assert proof['passed']
    print(json.dumps(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    run(args.raw,args.workers)
