import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from .experiment import job
from .report import report
from studies.reward_design.locomotion2d.adaptive_experience.run_study import worker
from studies.reward_design.locomotion2d.adaptive_experience.paths import canonical_path


def run(raw,workers=4):
    raw=canonical_path(raw);raw.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    assert torch.cuda.is_available();torch.set_num_threads(1);probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),allocated_bytes=torch.cuda.memory_allocated(),workers=workers)))
    results=[]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(job,seed,case,raw/'offline'/f'seed{seed}-{case}'):'offline'
                for seed in [100,103,106] for case in ['flat','rough1','rough3']}
            futures.update({pool.submit(worker,'P4',seed,raw/'fixed'):'fixed' for seed in range(200,210)})
            for future in as_completed(futures):
                results.append((futures[future],future.result()))
                (raw/'progress.json').write_text(json.dumps(dict(completed=len(results),total=19)))
        fixed=[r for kind,r in results if kind=='fixed']
        execution=dict(jobs=len(results),workers=workers,seconds=time.perf_counter()-started,
            new_training_steps=sum(r['training_steps'] for r in fixed),new_audit_steps=sum(r['audit_steps'] for r in fixed),new_offline_physical_steps=0)
        (raw/'execution.json').write_text(json.dumps(execution,indent=2))
        proof=report(raw,Path(__file__).resolve().parent/'results');assert proof['passed'];print(json.dumps(proof),flush=True)
    except BaseException as error:
        (raw/'failure.json').write_text(json.dumps(dict(error=repr(error))));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();run(a.raw,a.workers)
