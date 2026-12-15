import argparse,csv,json
from pathlib import Path
import numpy as np
from .audit import specs,key,summarize,checkpoint,ROOT,HERE
from .run_experiment import sha
from .analyze_results import audit_tables,training_tables,training_sources,decision
from .learner import GROUPS
from rl_lab.envs.robots2d import make_a2
from studies.reward_design.locomotion2d.flat_ground.verify_results import verify as verify_training


def verify_audit(folder):
    meta=json.loads((folder/'audit.json').read_text());w=np.asarray(meta['weights'])
    with np.load(folder/'traces.npz') as archive:v={k:archive[k] for k in archive.files}
    assert meta['actual_device']=='cuda:0' and meta['allocated_bytes']>0
    assert sha(checkpoint(meta['spec']))==meta['checkpoint_sha256'] and sha(folder/'traces.npz')==meta['trace_sha256']
    assert len(v['step'])==meta['executed_steps'] and v['raw'].shape==(meta['executed_steps'],len(w))
    assert all(np.isfinite(v[k]).all() for k in v)
    np.testing.assert_allclose(v['weighted'],v['raw']*w*meta['dt'],atol=1e-12,rtol=1e-12)
    episodes,terms,profiles=summarize(folder)
    assert len(episodes)==meta['episodes'] and len(terms)==meta['episodes']*len(w)
    for ep in episodes:
        mask=v['episode']==ep['episode'];ids=np.flatnonzero(mask);ids=ids[np.argsort(v['step'][ids])]
        assert v['ends'][ids[-1]].any() and not v['ends'][ids[:-1]].any()
        assert len(ids)<=meta['horizon'] and ep['survival_seconds']==len(ids)*meta['dt']
        matching=[r for r in terms if r['episode']==ep['episode']]
        np.testing.assert_allclose(sum(r['weighted_return'] for r in matching),ep['composite_return'],atol=1e-9)
        np.testing.assert_allclose(sum(r['discounted_return'] for r in matching),ep['composite_discounted'],atol=1e-9)
    np.testing.assert_allclose(sum(r['mean_reward_over_all_episodes']*25 for r in profiles),np.mean([r['composite_return'] for r in episodes]),atol=1e-9)
    return dict(complete=True,episodes=meta['episodes'],executed_steps=meta['executed_steps'],returns_recomputed=True,actual_device='cuda:0')


def suite(raw,report):
    for name,digest in json.loads((raw/'inputs.json').read_text()).items():assert sha(ROOT/name)==digest,name
    assert {p.name for p in (raw/'audit').iterdir()}=={key(s) for s in specs()}
    total=0
    for spec in specs():
        proof=verify_audit(raw/'audit'/key(spec));assert proof['episodes']==64;total+=proof['executed_steps']
    choice=decision(raw);assert choice==json.loads((raw/'decision.json').read_text())
    tables,provenance=training_tables(raw,choice);count=0
    for method,seed,path,reused in training_sources(raw,choice):
        proof=verify_training(path);assert proof['updates']==256 and proof['executed_steps']==524288
        if not reused:
            r=json.loads((path/'result.json').read_text());cfg=r['config'];assert cfg['episode_seconds']==10. and cfg['gamma']==.99 and cfg['gae_lambda']==.95
            assert r['method']==method and r['seed']==seed
            weights=json.loads((path/'startup.json').read_text())['weights'];original=make_a2().reward_weights
            assert weights=={k:v if method not in GROUPS or k in GROUPS[method] else 0. for k,v in original.items()}
            assert r['diagnostic_cost']==(choice['cost_per_step'] if method.startswith('B') else 0.)
            count+=1
    expected_paths=12+3*len(choice['conditional_methods']);assert count==expected_paths
    assert {p.name for p in (raw/'paths').iterdir()}=={f'{m}-seed{s}' for m in ['A2','A3','A4','A5']+choice['conditional_methods'] for s in [0,1,2]}
    for name,rs in {**audit_tables(raw),**tables}.items():
        with (report/f'{name}.csv').open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        assert actual==[{k:str(v) for k,v in row.items()} for row in rs],name
    assert json.loads((report/'decision.json').read_text())==choice and json.loads((report/'provenance.json').read_text())==provenance
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    assert (report/'RESULTS.md').is_file() and (report/'reward_ranking.png').is_file()
    assert sum(p.stat().st_size for p in report.iterdir())<5000000
    return dict(complete=True,audit_conditions=30,audit_episodes=1920,audit_steps=total,new_training_paths=count,new_updates=count*256,
                conditional_run=choice['run_conditional'],all_deliverables_verified=True,actual_device='cuda:0')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify_audit(a.input)))
