import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from .run_experiment import ROOT,HERE,sha


def verify(folder):
    r=json.loads((folder/'result.json').read_text());cfg=r['config'];startup=json.loads((folder/'startup.json').read_text())
    for name,digest in json.loads((folder/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    assert startup['actual_device']==r['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and startup['environments']==cfg['environments']
    assert r['executed_steps']==cfg['updates']*cfg['environments']*cfg['rollout_steps'] and len(r['diagnostics'])==cfg['updates']
    assert r['audit_steps']==sum(a['executed_steps'] for a in r['evaluations'])
    for i,d in enumerate(r['diagnostics'],1):
        assert d['update']==i and d['total_steps']==i*cfg['environments']*cfg['rollout_steps']
        assert all(np.isfinite(d[k]) for k in ['actor_delta_norm','approximate_kl','clip_fraction','update_seconds','rollout_seconds']) and d['actor_delta_norm']>0
    for a in r['training_episodes']:
        assert a['terminated'] or a['truncated']
        assert a['steps']<=round(cfg['episode_seconds']/.02) and not (a['success'] and a['terminated'])
    final=[e for e in r['evaluations'] if e['update']==cfg['updates']]
    assert len(final)==2 and {a['noise'] for a in final}=={0.,1.}
    assert all(a['episodes']==cfg['final_evaluation_episodes'] for a in final)
    first=torch.load(folder/'step0.pt',map_location='cpu',weights_only=True);last=torch.load(folder/f"step{cfg['updates']}.pt",map_location='cpu',weights_only=True)
    assert last['updates']==cfg['updates'] and last['executed_steps']==r['executed_steps'] and not last['resume_supported']
    for v in last['policy'].values():assert torch.isfinite(v).all()
    delta=sum(float((last['policy'][k]-first['policy'][k]).square().sum()) for k in first['policy'] if k.startswith('actor.') or k=='log_std')
    assert delta>0 and len(last['optimizer']['state'])>0
    return dict(complete=True,actual_device='cuda:0',actor_delta_squared=delta,executed_steps=r['executed_steps'],updates=cfg['updates'],accounting_verified=True)


def suite(raw,report):
    from .analyze_results import build
    cfg_paths=[raw/f'{method}-seed{s}' for method in ['composite','goal_only'] for s in [0,1,2]]
    for path in cfg_paths:
        proof=verify(path);assert proof['updates']==256 and proof['executed_steps']==524288
        cfg=json.loads((path/'result.json').read_text())['config'];assert cfg['episode_seconds']==10. and cfg['command']==1. and cfg['final_evaluation_episodes']==64
    expected,provenance=build(raw)
    for name,rs in expected.items():
        with (report/f'{name}.csv').open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        assert actual==[{k:str(v) for k,v in row.items()} for row in rs],name
    assert json.loads((report/'provenance.json').read_text())==provenance
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert (report/'RESULTS.md').is_file() and (report/'learning_curves.png').is_file()
    assert sum(p.stat().st_size for p in report.iterdir())<2000000
    return dict(complete=True,paths=6,updates=1536,training_steps=3145728,actual_device='cuda:0',all_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
