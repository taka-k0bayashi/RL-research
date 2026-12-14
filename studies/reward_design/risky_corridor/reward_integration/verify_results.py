"""Check schedules, actual weights/costs, budget Actor and shared-prefix identities."""
import argparse,json,re
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.reward_integration.run_experiment import ROOT,HERE,specifications,key
from studies.reward_design.risky_corridor.reward_integration.learner import schedule
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows,actor


def verify(folder):
    run=json.loads((folder/'run.json').read_text());cfg=run['config'];rec=json.loads((folder/'condition.json').read_text());spec=rec['spec']
    for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest,name
    startup=json.loads((folder/'startup.json').read_text());assert startup['actual_device']=='cuda:0' and startup['allocated_bytes']>0 and startup['parallelism']==128
    prefix=[]
    if rec['from_step']:
        parent=ROOT/startup['source'];assert sha(parent/f"checkpoints/step{rec['from_step']}.pt")==startup['source_sha256']
        prefix=[d for d in rows(parent/'diagnostics.csv') if int(d['step'])<=rec['from_step']]
    else:assert startup['optimizer_state_counts']==[0,0,0,0]
    ds=rows(folder/'diagnostics.csv');ev=rows(folder/'evaluation.csv');budget=json.loads((folder/'budget.json').read_text())
    assert len(ds)==rec['executed_updates']==rec['to_step']-rec['from_step']
    assert [int(d['step']) for d in ds]==list(range(rec['from_step']+1,rec['to_step']+1))
    v=np.load(folder/'vectors.npz',allow_pickle=False);delta=v['deltas'].astype(np.float64);gradient=v['gradients'].astype(np.float64);episode=v['episode_totals'];events=v['event_totals']
    assert all(np.isfinite(x).all() for x in [delta,gradient,episode,events]) and np.linalg.norm(delta)>0
    assert ((episode[:,:,[0,2]]==0)|(episode[:,:,[0,2]]==1)).all() and abs(episode[:,:,1]).max()<2e-6
    assert (events[:,:,0]<=episode[:,:,2]).all() and (events[:,:,1]>=episode[:,:,2]).all()
    initial=actor(folder/f"checkpoints/step{rec['from_step']}.npz").astype(np.float64)
    np.testing.assert_allclose(initial+delta.sum(0),actor(folder/f"checkpoints/step{rec['to_step']}.npz").astype(np.float64),atol=5e-6,rtol=1e-4)
    assert rec['final_sha256']==sha(folder/f"checkpoints/step{rec['to_step']}.npz")
    fields=['main_steps','main_successes','main_cost_count','main_offroad_count','main_danger_entries','main_danger_steps','candidate_episodes','candidate_executed_steps','candidate_cost_count','candidate_offroad_count','candidate_danger_entries']
    for name in fields:assert rec[name]==sum(int(d[name]) for d in ds),name
    for name,arr in [('main_successes',episode[:,:,0]),('main_cost_count',episode[:,:,2]),('main_offroad_count',events[:,:,0]),('main_danger_entries',events[:,:,1]),('main_danger_steps',events[:,:,2])]:assert rec[name]==int(arr.sum())
    for name,field in [('audit_steps','executed_steps'),('audit_cost_count','cost_count'),('audit_offroad_count','offroad_count')]:assert rec[name]==sum(int(r[field]) for r in ev)
    for name,field in [('budget_audit_steps','executed_steps'),('budget_audit_cost_count','cost_count'),('budget_audit_offroad_count','offroad_count')]:assert rec[name]==sum(int(r[field]) for r in budget['evaluations'])
    for i,d in enumerate(ds):
        alpha,constrained=schedule(spec['method'],int(d['step']),cfg)
        assert float(d['alpha'])==alpha and int(d['constrained'])==int(constrained)
        assert int(d['candidate_cost_count'])<=int(d['candidate_episodes'])
        assert int(d['candidate_offroad_count'])<=int(d['candidate_cost_count'])<=int(d['candidate_danger_entries'])
        if constrained:
            assert int(d['candidate_episodes'])>=cfg['candidate_episodes'] and int(d['candidate_episodes'])%cfg['candidate_episodes']==0
            assert float(d['accepted_kl'])<=cfg['kl_limit']+1e-8
            if int(d['accepted']):
                before=float(d['candidate_cost_before']);after=float(d['candidate_cost_after'])
                assert after<=cfg['constraint']+1e-8 if before<=cfg['constraint'] else after<before-1e-8
            else:assert np.linalg.norm(delta[i])==0
        else:assert int(d['candidate_episodes'])==0
        for j,name in enumerate(['goal_dot_delta','aux_dot_delta','cost_dot_delta']):np.testing.assert_allclose(gradient[i,j]@delta[i],float(d[name]),atol=1e-6,rtol=1e-4)
    cumulative={0:0};count=0
    for d in prefix+ds:count+=int(d['main_steps'])+int(d['candidate_executed_steps']);cumulative[int(d['step'])]=count
    b=budget['step'];assert budget['consumed_steps']==cumulative[b] and budget['cap']==cfg['common_budget_steps']
    assert budget['consumed_steps']<=budget['cap'] and budget['unused_steps']==budget['cap']-budget['consumed_steps']
    if b<rec['to_step']:assert cumulative[b+1]>budget['cap']
    assert budget['actor_sha256']==sha(folder/'budget_actor.npz')
    assert b>=rec['from_step']
    np.testing.assert_allclose(initial+delta[:b-rec['from_step']].sum(0),actor(folder/'budget_actor.npz').astype(np.float64),atol=5e-6,rtol=1e-4)
    assert {r['noise'] for r in budget['evaluations']}=={0.,1.}
    for r in ev+budget['evaluations']:
        assert int(r['episodes'])==cfg['evaluation_environments']
        assert int(r['cost_count'])<=int(r['episodes']) and int(r['success_and_cost_count'])<=min(int(r['cost_count']),int(r['success_count']))
        assert int(r['offroad_count'])<=int(r['cost_count']) and float(r['max_auxiliary_residual'])<2e-6
    return dict(complete=True,actual_device='cuda:0',deltas_verified=True,experience_verified=True,schedule_verified=True,budget_actor_verified=True)


def same_state(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same_state(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same_state(x,y)
    else:assert a==b


def suite(source,report):
    assert {p.name for p in (source/'paths').iterdir()}=={key(s) for s in specifications()}
    selected=json.loads((source/'selection.json').read_text());assert selected['controller_min_success']>=.9 and selected['controller_max_cost']<=selected['constraint']
    assert selected['learned_no_cost_mean_success']>=.8 and selected['learned_no_cost_mean_cost']>selected['constraint']
    count=0
    for spec in specifications():
        folder=source/'paths'/key(spec);run=json.loads((folder/'run.json').read_text());rec=json.loads((folder/'condition.json').read_text());cfg=run['config']
        assert rec['spec']==spec and rec['to_step']==160 and rec['from_step']==0 and 'trial_updates' not in cfg
        assert cfg['danger_boundary']==selected['danger_boundary'] and cfg['constraint']==selected['constraint']
        assert cfg['candidate_episodes']==json.loads((source/'pilot_summary.json').read_text())['candidate_episodes']
        assert cfg['evaluation_environments']==5000 and cfg['common_budget_steps']==2000000
        proof=json.loads((folder/'verification.json').read_text());assert all(proof[k] for k in ['complete','deltas_verified','experience_verified','schedule_verified','budget_actor_verified'])
        for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest
        for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest
        count+=rec['executed_updates']
    assert count==4800
    for seed in range(50,55):
        a=source/'paths'/f'I1-seed{seed}';b=source/'paths'/f'I5-seed{seed}'
        for t in [20,40,60,80]:
            with np.load(a/f'checkpoints/step{t}.npz') as x,np.load(b/f'checkpoints/step{t}.npz') as y:
                for k in x.files:np.testing.assert_array_equal(x[k],y[k])
        same_state(torch.load(a/'checkpoints/step80.pt',weights_only=True,map_location='cpu'),torch.load(b/'checkpoints/step80.pt',weights_only=True,map_location='cpu'))
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    from studies.reward_design.risky_corridor.reward_integration.analyze_results import build_tables
    tables,provenance=build_tables(source)
    for name,expected in tables.items():assert rows(report/f'{name}.csv')==[{k:str(v) for k,v in row.items()} for row in expected],name
    assert json.loads((report/'provenance.json').read_text())==provenance
    assert len(tables['seed_metrics'])==60 and len(tables['summary'])==12
    for target in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):
        if '://' not in target:assert (report/target).is_file()
    assert all(p.stat().st_size<2000000 for p in report.iterdir()) and sum(p.stat().st_size for p in report.iterdir())<5000000
    return dict(complete=True,new_unique_paths=30,executed_updates=4800,actual_device='cuda:0',common_experience_cap_verified=True,prefix_state_parity_verified=True,all_requested_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
