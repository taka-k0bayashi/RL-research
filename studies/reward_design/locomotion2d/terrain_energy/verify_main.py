"""Verify actual source inheritance, held-out pairing, traces and final tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from .run_experiment import HERE, ROOT, sha


def equal(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b


def verify(raw, out):
    raw,out=Path(raw).resolve(),Path(out).resolve()
    spec=json.loads((raw/'spec.json').read_text())
    completed=json.loads((raw/'completion.json').read_text())
    assert completed['complete'] and completed['verified']
    assert spec['seeds']==list(range(100,110)) and spec['updates']==128 and spec['episodes']==32
    sources=0;trace_endpoints=0
    for seed in spec['seeds']:
        source=None
        ground={}
        for method in ['J0','J1','J2','J3']:
            folder=raw/'paths'/f'{method}-seed{seed}'
            startup=json.loads((folder/'startup.json').read_text())
            if source is None:
                source=torch.load(ROOT/startup['source'],map_location='cpu',weights_only=True)
            initial=torch.load(folder/'step0.pt',map_location='cpu',weights_only=True)
            assert all(equal(initial[k],source[k]) for k in ['policy','optimizer','torch_rng','cuda_rng'])
            sources+=1
            ground[method]=startup['terrain_sha256']
            assert startup['rough']==(method in ['J2','J3'])
            assert startup['cost']==('work' if method in ['J1','J3'] else 'a3')
            assert startup['ground_shape_types']==(['b2ChainShape'] if startup['rough'] else ['b2EdgeShape'])
        assert ground['J0']==ground['J1'] and ground['J2']==ground['J3']
        for terrain in ['flat','rough']:
            reference=None
            for method in ['H0','J0','J1','J2','J3']:
                folder=raw/'audits'/f'{method}-seed{seed}-{terrain}'
                audit=json.loads((folder/'result.json').read_text())
                pairing=[audit[k] for k in ['reset_seed','epsilon_seed','terrain_sha256']]
                if reference is None:
                    reference=pairing
                assert pairing==reference
                assert len(audit['rows'])==32 and len(audit['traces'])==32
                # Re-derive one independent complete trace per audit, including failures.
                row=audit['rows'][0]
                with np.load(folder/'episode0.npz') as data:
                    features=data['features']
                    assert row['length']==len(features) and row['fall']==bool(data['ends'][-1,0])
                    success=bool(not data['ends'][-1,0] and len(features)==500 and features[-1,8]>=5.
                                 and np.sqrt(features[:,10].mean())<=.5)
                    assert row['success']==success
                    assert abs(row['work']-features[:,1].sum())<1e-8
                    assert abs(row['torque_square']-features[:,0].sum())<1e-8
                trace_endpoints+=1
    inputs=json.loads((raw/'execution_inputs.json').read_text())
    assert all(sha(ROOT/name)==digest for name,digest in inputs['files'].items())
    for name,digest in json.loads((out/'manifest.json').read_text()).items():
        assert sha(out/name)==digest
    with (out/'seed_metrics.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==100
    with (out/'episodes.csv').open(newline='',encoding='utf-8') as stream:
        episodes=list(csv.DictReader(stream))
    assert len(episodes)==3200
    assert completed['training_steps']==10485760
    assert sum(int(r['length']) for r in episodes)==completed['audit_steps']
    proof=dict(passed=True,actual_source_states_verified=sources,paired_audits_verified=100,
        independently_rederived_trace_endpoints=trace_endpoints,training_paths=40,audits=100,
        episodes=3200,training_steps=10485760,audit_steps=completed['audit_steps'],
        delegated_input_hashes_verified=True,output_manifest_verified=True)
    (out/'verification.json').write_text(json.dumps(proof,indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'},indent=2))
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=ROOT/'runs/locomotion2d-terrain-energy/main')
    parser.add_argument('--output',type=Path,default=HERE/'results/main')
    args=parser.parse_args()
    print(json.dumps(verify(args.raw,args.output)))
