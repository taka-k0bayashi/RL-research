"""Qualified sources, all L arms, equal-budget audits, analysis and verification."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from .learner import prepare,train,create,load
from .evaluate import evaluate
from .settings import *
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha


def reference_worker(seed,raw):
    raw=Path(raw);r=prepare(seed,raw/'references'/f'seed{seed}')
    if not r['qualified']:raise RuntimeError(f'Independent source qualification failed: seed{seed}')
    return dict(seed=seed,physical_steps=r['physical_steps'],seconds=r['seconds'])


def audit_checkpoint(checkpoint,seed,folder):
    p,opt,cfg,_=create(seed);state=torch.load(checkpoint,map_location='cpu',weights_only=True);load(p,opt,state)
    audits=[]
    for case in AUDIT_CASES:
        path=folder/case;r=evaluate(p,cfg,panel_seed(seed,kind='audit'),case,path,EPISODES)
        audits.append(dict(case=case,result=str((path/'result.json').relative_to(ROOT)),sha256=sha(path/'result.json'),
            checkpoint=str(Path(checkpoint).relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),physical_steps=r['physical_steps']))
    return audits


def path_worker(method,seed,raw):
    raw=Path(raw);coefficient=json.loads((Path(__file__).parent/'calibration.json').read_text())['work_coefficient']
    folder=raw/'paths'/f'{method}-seed{seed}'
    r=train(method,seed,folder,raw/'references'/f'seed{seed}',coefficient)
    unique={UPDATES:r['ledger'][-1],r['budget_endpoint']['update']:r['budget_endpoint']};audits=[]
    for update,record in unique.items():
        for a in audit_checkpoint(ROOT/record['checkpoint'],seed,folder/'audits'/f'update{update}'):
            audits.append(dict(update=update,**a))
    result=dict(method=method,seed=seed,final_update=UPDATES,budget_update=r['budget_endpoint']['update'],audits=audits)
    (folder/'audit_map.json').write_text(json.dumps(result,indent=2))
    return dict(method=method,seed=seed,training_steps=r['training_steps'],selection_steps=r['selection_steps'],
        reference_charge=r['reference_charge'],training_selection_seconds=r['seconds'],audit_steps=sum(a['physical_steps'] for a in audits))


def source_audit_worker(seed,raw):
    _,_,_,parent=create(seed);audits=audit_checkpoint(parent,seed,Path(raw)/'source_audits'/f'seed{seed}')
    result=dict(seed=seed,audits=audits);folder=Path(raw)/'source_audits'/f'seed{seed}'
    (folder/'audit_map.json').write_text(json.dumps(result,indent=2));return result


def run(raw,workers=4):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);probe=torch.ones(8,device='cuda');assert probe.sum().item()==8
    raw=Path(raw).resolve();raw.mkdir(parents=True,exist_ok=False)
    (raw/'startup.json').write_text(json.dumps(dict(actual_device=str(probe.device),allocated_bytes=torch.cuda.memory_allocated(),
        device_name=torch.cuda.get_device_name(0),torch_version=torch.__version__,cuda_version=torch.version.cuda,workers=workers)))
    del probe;torch.cuda.empty_cache();started=time.perf_counter();refs=[];paths=[];sources=[]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(reference_worker,range(100,110),[raw]*10):refs.append(r)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks={pool.submit(path_worker,m,s,raw):(m,s) for s in range(100,110) for m in METHODS}
            for future in as_completed(tasks):
                paths.append(future.result())
                (raw/'progress.json').write_text(json.dumps(dict(stage='training_and_audits',completed=len(paths),total=50,paths=paths)))
                print(f'Completed {len(paths)}/50 L training+audit paths',flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            sources=list(pool.map(source_audit_worker,range(100,110),[raw]*10))
    except BaseException as error:
        (raw/'failure.json').write_text(json.dumps(dict(error=repr(error))));raise
    execution=dict(reference_records=refs,path_records=paths,seconds=time.perf_counter()-started,
        training_steps=sum(r['training_steps'] for r in paths),selection_steps=sum(r['selection_steps'] for r in paths),
        shared_reference_steps=sum(r['physical_steps'] for r in refs),
        audit_steps=sum(r['audit_steps'] for r in paths)+sum(a['physical_steps'] for r in sources for a in r['audits']))
    assert execution['training_steps']==13107200
    execution['actual_total_steps']=execution['training_steps']+execution['selection_steps']+execution['shared_reference_steps']+execution['audit_steps']
    (raw/'execution.json').write_text(json.dumps(execution,indent=2))
    from .analyze import analyze
    from .verify import verify
    out=Path(__file__).resolve().parent/'results';analyze(raw,out);proof=verify(raw,out)
    assert proof['passed'];print(json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();run(a.raw,a.workers)
