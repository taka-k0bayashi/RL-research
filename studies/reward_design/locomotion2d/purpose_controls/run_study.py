"""Complete training, fixed endpoint audits, analysis and verification in one batch."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import torch
from rl_lab.algorithms.locomotion_ppo import Policy
from .experiment import train,audit


def worker(task):
    method,seed,root,updates,episodes=task;root=Path(root)
    folder=root/'paths'/f'{method}-seed{seed}';training=train(method,seed,folder,updates)
    checkpoint=folder/f'step{updates}.pt'
    audits=[audit(checkpoint,method,seed,cm,root/'audits'/f'{method}-seed{seed}-cm{cm}',episodes) for cm in [0,1,2,3,5]]
    return dict(method=method,seed=seed,training_steps=training['executed_steps'],training_seconds=training['seconds'],
        audit_steps=sum(r['physical_steps'] for r in audits),audit_seconds=sum(r['seconds'] for r in audits))


def run(raw,workers=4):
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1);probe=Policy(30,8).cuda()
    with torch.no_grad():
        dist=probe.distribution(probe.normalize(torch.zeros((1,30),device='cuda')))
        assert torch.isfinite(dist.loc).all()
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(next(probe.parameters()).device),
        actual_cuda_inference_verified=True,allocated_bytes=torch.cuda.memory_allocated(),
        device_name=torch.cuda.get_device_name(0),workers=workers),indent=2))
    del probe,dist;torch.cuda.empty_cache()
    spec=dict(methods=['K0','K1'],seeds=list(range(100,110)),updates=128,episodes=16,
        training_paths=20,audits=100,amplitudes_cm=[0,1,2,3,5],workers=workers)
    (raw/'spec.json').write_text(json.dumps(spec,indent=2));started=time.perf_counter();records=[]
    tasks=[(m,s,str(raw),128,16) for s in range(100,110) for m in ['K0','K1']]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,t):t for t in tasks}
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except BaseException as error:
                (raw/'failure.json').write_text(json.dumps(dict(task=futures[future],error=repr(error)),indent=2));raise
            (raw/'progress.json').write_text(json.dumps(dict(completed=len(records),total=20,
                seconds=time.perf_counter()-started,records=records),indent=2))
            print(f'Completed {len(records)}/20 training+audit paths',flush=True)
    execution=dict(complete=True,records=records,training_steps=sum(r['training_steps'] for r in records),
        audit_steps=sum(r['audit_steps'] for r in records),seconds=time.perf_counter()-started)
    assert execution['training_steps']==5242880
    (raw/'execution.json').write_text(json.dumps(execution,indent=2))
    from .analyze import analyze
    from .verify import verify
    out=Path(__file__).resolve().parent/'results'
    analyze(raw,out);proof=verify(raw,out);assert proof['passed'];print(json.dumps(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();run(args.raw,args.workers)
