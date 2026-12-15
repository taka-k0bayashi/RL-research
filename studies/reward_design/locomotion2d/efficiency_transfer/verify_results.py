import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from .run_experiment import ROOT,HERE,sha,configured,source
from .learner import weights
from .audit import specs,key,checkpoint,summarize
from .analyze_results import build,training_sources,reward_identity
from studies.reward_design.locomotion2d.flat_ground.verify_results import verify as verify_training


def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a.cpu(),b.cpu())
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


def verify_path(path):
    proof=verify_training(path);r=json.loads((path/'result.json').read_text());method=r['method'];cfg=r['config'];startup=json.loads((path/'startup.json').read_text())
    assert startup['weights']==weights(method)
    if method.startswith('D'):
        assert startup['source_sha256']==sha(source(r['seed'])) and startup['environment_reset_seed']==r['seed']+100
        assert not startup['normalizer_reinitialized'] and not startup['exact_physics_resume'] and startup['optimizer_state_count']>0
        initial=torch.load(path/'step0.pt',weights_only=True,map_location='cpu');parent=torch.load(source(r['seed']),weights_only=True,map_location='cpu')
        for name in ['policy','optimizer','torch_rng','cuda_rng']:equal(initial[name],parent[name])
        assert r['shared_prefix_steps']==524288
    else:assert startup['optimizer_state_count']==0 and r['shared_prefix_steps']==0
    return dict(**proof,restoration_verified=True,weights_verified=True)


def verify_audit(folder):
    meta=json.loads((folder/'audit.json').read_text())
    with np.load(folder/'traces.npz') as f:v={k:f[k] for k in f.files}
    assert meta['actual_device']=='cuda:0' and meta['allocated_bytes']>0 and sha(ROOT/meta['checkpoint'])==meta['checkpoint_sha256']
    assert sha(folder/'traces.npz')==meta['trace_sha256'] and len(v['step'])==meta['executed_steps']
    assert all(np.isfinite(a).all() for a in v.values())
    assert v['substeps'].shape==(meta['executed_steps'],4,2) and (v['substeps']>=0).all()
    np.testing.assert_allclose(v['features'][:,:2],v['substeps'].sum(1),atol=1e-9,rtol=1e-12)
    np.testing.assert_allclose(v['features'][:,2],v['substeps'][:,-1,0]*4,atol=1e-9,rtol=1e-12)
    rows,bins=summarize(folder)
    for row in rows:
        ids=np.flatnonzero(v['episode']==row['episode']);ids=ids[np.argsort(v['step'][ids])]
        assert np.array_equal(v['step'][ids],np.arange(len(ids))) and len(ids)<=500
        assert v['ends'][ids[-1]].any() and not v['ends'][ids[:-1]].any()
        assert row['length']==len(ids) and row['survival_seconds']==len(ids)*.02
        assert not (row['fall'] and row['success'])
        assert row['motor_torque_square']>=0 and row['mechanical_abs_work']>=0
    assert sum(r['steps'] for r in bins if not r['upright'])==meta['executed_steps']
    return dict(complete=True,episodes=meta['episodes'],executed_steps=meta['executed_steps'],work_verified=True,actual_device='cuda:0')


def suite(raw,report):
    for name,digest in json.loads((raw/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest,name
    count=0;updates=0;steps=0
    for method,seed,path,reused in training_sources(raw):
        if reused:continue
        proof=verify_path(path);r=json.loads((path/'result.json').read_text());assert r['config']==configured(method) and r['method']==method and r['seed']==seed
        count+=1;updates+=proof['updates'];steps+=proof['executed_steps']
    assert count==30 and updates==5760 and steps==11796480
    assert {p.name for p in (raw/'paths').iterdir()}=={f'{m}-seed{s}' for m in ['C1','C2','C3','C4','C5','D0','D1','D2','D3','D4'] for s in [0,1,2]}
    assert {p.name for p in (raw/'audit').iterdir()}=={key(s) for s in specs()}
    for spec in specs():
        folder=raw/'audit'/key(spec);proof=verify_audit(folder);assert proof['episodes']==64
        meta=json.loads((folder/'audit.json').read_text());assert meta['spec']==spec and meta['checkpoint']==str(checkpoint(raw,spec).relative_to(ROOT))
    tables,provenance=build(raw)
    for name,rs in tables.items():
        with (report/f'{name}.csv').open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        assert actual==[{k:str(v) for k,v in r.items()} for r in rs],name
    assert json.loads((report/'provenance.json').read_text())==provenance
    identity=reward_identity();assert identity==json.loads((report/'reward_identity.json').read_text()) and identity['max_identity_error']<1e-10
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert (report/'RESULTS.md').is_file() and (report/'learning_outcomes.png').is_file()
    assert sum(p.stat().st_size for p in report.iterdir())<5000000
    return dict(complete=True,new_training_paths=30,new_updates=5760,new_training_steps=11796480,audit_conditions=72,audit_episodes=4608,actual_device='cuda:0',all_deliverables_verified=True,D5_executed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify_audit(a.input) if a.audit else verify_path(a.input)))
