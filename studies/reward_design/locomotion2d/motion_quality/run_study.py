import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from .experiment import job,METHODS
from .report import report
from studies.reward_design.locomotion2d.adaptive_experience.paths import canonical_path


def run(raw,workers=4,episodes=4):
    raw=canonical_path(raw);raw.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    assert torch.cuda.is_available();torch.set_num_threads(1);probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),allocated_bytes=torch.cuda.memory_allocated(),workers=workers,episodes=episodes,new_training_steps=0)))
    results=[]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(job,method,seed,raw/f'{method}-seed{seed}',episodes) for seed in range(200,210) for method in METHODS]
            for future in as_completed(futures):
                results.append(future.result());(raw/'progress.json').write_text(json.dumps(dict(completed=len(results),total=60)))
        execution=dict(jobs=len(results),workers=workers,episodes=episodes,seconds=time.perf_counter()-started,
            physical_steps=sum(r['physical_steps'] for r in results),new_training_steps=0)
        (raw/'execution.json').write_text(json.dumps(execution,indent=2))
        proof=report(raw,Path(__file__).resolve().parent/'results',episodes);assert proof['passed'];print(json.dumps(proof),flush=True)
    except BaseException as error:
        (raw/'failure.json').write_text(json.dumps(dict(error=repr(error))));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--episodes',type=int,default=4)
    a=p.parse_args();run(a.raw,a.workers,a.episodes)
