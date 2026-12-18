import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import torch
from .diagnostics import baseline_job,finite_job
from .report import report
from studies.reward_design.locomotion2d.adaptive_experience.paths import canonical_path
from studies.reward_design.locomotion2d.adaptive_experience.run_study import worker


def task(kind,arguments):
    if kind=='baseline':return baseline_job(*arguments)
    if kind=='finite':return finite_job(*arguments)
    assert kind=='fixed'
    return worker(*arguments)


def run(raw,workers=4):
    raw=canonical_path(raw);raw.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    assert torch.cuda.is_available();torch.set_num_threads(1)
    probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),allocated_bytes=torch.cuda.memory_allocated(),workers=workers)))
    tasks=[]
    for seed in [100,103,106]:
        for case in ['flat','rough1','rough3']:
            tasks.append(('baseline',(seed,case,raw/'baseline'/f'seed{seed}-{case}')))
            for damping in [.01,.1,1.]:tasks.append(('finite',(seed,case,damping,raw/'finite'/f'seed{seed}-{case}-d{damping:g}')))
    # The reused adaptive worker writes paths/; fixed results live under fixed/paths.
    tasks += [('fixed',('P3',seed,raw/'fixed')) for seed in range(200,210)]
    results=[]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(task,kind,args):kind for kind,args in tasks}
            for future in as_completed(futures):
                results.append((futures[future],future.result()))
                (raw/'progress.json').write_text(json.dumps(dict(completed=len(results),total=len(tasks))))
        fixed=[r for kind,r in results if kind=='fixed'];finite=[r for kind,r in results if kind=='finite']
        execution=dict(jobs=len(results),workers=workers,seconds=time.perf_counter()-started,
            new_training_steps=sum(r['training_steps'] for r in fixed),new_audit_steps=sum(r['audit_steps'] for r in fixed),
            finite_steps=sum(r['physical_steps'] for r in finite))
        (raw/'execution.json').write_text(json.dumps(execution,indent=2))
        proof=report(raw,Path(__file__).resolve().parent/'results');assert proof['passed'];print(json.dumps(proof),flush=True)
    except BaseException as error:
        (raw/'failure.json').write_text(json.dumps(dict(error=repr(error))));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',required=True);parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args();run(a.raw,a.workers)
