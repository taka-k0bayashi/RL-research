import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from .learner import train
from .report import report
from .paths import canonical_path
from studies.reward_design.locomotion2d.n_confirmation.run_study import audit_checkpoint
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT


def worker(method,seed,raw):
    raw=canonical_path(raw);folder=raw/'paths'/f'{method}-seed{seed}'
    source_root=ROOT/'runs/locomotion2d-n-confirmation/main/sources'/f'seed{seed}'
    r=train(method,seed,folder,source_root);assert r['budget_endpoint']['update']==128
    audits=[dict(update=128,**a) for a in audit_checkpoint(ROOT/r['ledger'][-1]['checkpoint'],seed,folder/'audits'/'update128',source_root)]
    (folder/'audit_map.json').write_text(json.dumps(dict(method=method,seed=seed,audits=audits),indent=2))
    return dict(method=method,seed=seed,training_steps=r['training_steps'],audit_steps=sum(a['physical_steps'] for a in audits),seconds=r['seconds'])


def run(raw,workers=4):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    raw=canonical_path(raw);raw.mkdir(parents=True,exist_ok=False);started=time.perf_counter();paths=[]
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),allocated_bytes=torch.cuda.memory_allocated(),
        device_name=torch.cuda.get_device_name(0),workers=workers,P0_reused=True)))
    del probe;torch.cuda.empty_cache()
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(worker,m,s,raw) for s in range(200,210) for m in ['P1','P2']]
            for future in as_completed(futures):
                paths.append(future.result())
                (raw/'progress.json').write_text(json.dumps(dict(completed=len(paths),total=20,paths=paths)))
    except BaseException as error:
        (raw/'failure.json').write_text(json.dumps(dict(error=repr(error))));raise
    execution=dict(new_paths=20,training_steps=sum(r['training_steps'] for r in paths),
        audit_steps=sum(r['audit_steps'] for r in paths),seconds=time.perf_counter()-started,paths=paths)
    execution['actual_total_steps']=execution['training_steps']+execution['audit_steps']
    (raw/'execution.json').write_text(json.dumps(execution,indent=2))
    proof=report(raw,Path(__file__).resolve().parent/'results');assert proof['passed'];print(json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();run(a.raw,a.workers)
