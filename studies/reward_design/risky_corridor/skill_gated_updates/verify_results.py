"""Reconstruct gates/dual feedback, budget Actors and all independent report cohorts."""
import argparse,copy,json,re
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.skill_gated_updates.run_experiment import ROOT,HERE,COUNT_FIELDS,specifications,preliminary_specs,key,old_path,algorithmic
from studies.reward_design.risky_corridor.skill_gated_updates.learner import controls
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha,actor
from studies.reward_design.risky_corridor.reward_integration.verify_results import verify as verify_old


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
    decision_rows=rows(folder/'decisions.csv') if (folder/'decisions.csv').exists() else []
    decision_by_step={int(r['completed_updates']):r for r in decision_rows};used=[]
    assert len(ds)==rec['executed_updates']==rec['to_step']-rec['from_step']
    assert [int(d['step']) for d in ds]==list(range(rec['from_step']+1,rec['to_step']+1))
    v=np.load(folder/'vectors.npz',allow_pickle=False);delta=v['deltas'].astype(np.float64);gradient=v['gradients'].astype(np.float64);episode=v['episode_totals'];events=v['event_totals']
    assert all(np.isfinite(a).all() for a in [delta,gradient,episode,events]) and np.linalg.norm(delta)>0
    assert ((episode[:,:,[0,2]]==0)|(episode[:,:,[0,2]]==1)).all() and abs(episode[:,:,1]).max()<2e-6
    assert (events[:,:,0]<=episode[:,:,2]).all() and (events[:,:,1]>=episode[:,:,2]).all()
    initial=actor(folder/f"checkpoints/step{rec['from_step']}.npz").astype(np.float64)
    np.testing.assert_allclose(initial+delta.sum(0),actor(folder/f"checkpoints/step{rec['to_step']}.npz").astype(np.float64),atol=5e-6,rtol=1e-4)
    assert rec['final_sha256']==sha(folder/f"checkpoints/step{rec['to_step']}.npz")
    for name in COUNT_FIELDS:assert rec[name]==sum(int(d[name]) for d in ds),name
    for name,arr in [('main_successes',episode[:,:,0]),('main_cost_count',episode[:,:,2]),('main_offroad_count',events[:,:,0]),('main_danger_entries',events[:,:,1]),('main_danger_steps',events[:,:,2])]:assert rec[name]==int(arr.sum())
    state=copy.deepcopy(startup['gate_state'])
    for i,d in enumerate(ds):
        t=int(d['step']);completed=t-1;method=spec['method'];decision=None
        assert int(d['seen_successes_before'])==state['seen_successes']
        if method in ['J4','J5','J6']:
            if state['remove_step'] is None and completed>=cfg['auxiliary_removal_step'] and state['seen_successes']>0:state['remove_step']=completed
            remove=state['remove_step']
            earliest=max(cfg['constraint_start_step']-1,(remove or 0)+cfg['goal_only_minimum_updates'])
            eligible=method in ['J4','J5'] and remove is not None and state['ready_step'] is None and completed>=earliest and completed%cfg['readiness_interval']==0
            if eligible:
                decision=decision_by_step[completed];used.append(completed)
                assert int(decision['episodes'])==cfg['readiness_episodes'] and int(decision['evaluation_seed'])==39000000+spec['seed']*10000+completed
                ready=float(decision['success'])>=cfg['readiness_success'];assert ready==(decision['ready']=='True')
                if ready:state['ready_step']=completed
        alpha,mode=controls(method,t,state,cfg);assert float(d['alpha'])==alpha and d['mode']==mode
        assert int(d['remove_step'])==(-1 if state['remove_step'] is None else state['remove_step'])
        assert int(d['ready_step'])==(-1 if state['ready_step'] is None else state['ready_step'])
        initialize=mode=='standard' and not state['composite_initialized'];assert int(d['composite_initialized_now'])==int(initialize)
        if initialize:state['composite_initialized']=True
        weight=state['beta'] if mode=='pd' else cfg['fixed_mc_weight'] if mode=='mc' else cfg['fixed_standard_weight'] if mode=='standard' else 0.
        assert float(d['beta_used'])==weight
        if mode=='pd':state['beta']=min(cfg['dual_max'],max(0.,state['beta']+cfg['dual_rate']*(int(d['main_cost_count'])/cfg['environments']-cfg['constraint'])))
        assert abs(float(d['beta_next'])-state['beta'])<1e-12
        state['seen_successes']+=int(d['main_successes']);assert int(d['seen_successes_after'])==state['seen_successes']
        for field in ['episodes','executed_steps','cost_count','offroad_count','danger_entries']:assert int(d[f'decision_{field}'])==(int(decision[field]) if decision else 0)
        if mode=='cpo':
            assert int(d['constrained'])==1 and int(d['candidate_episodes'])>=cfg['candidate_episodes']
            assert int(d['candidate_episodes'])%cfg['candidate_episodes']==0 and float(d['accepted_kl'])<=cfg['kl_limit']+1e-8
            if int(d['accepted']):
                before=float(d['candidate_cost_before']);after=float(d['candidate_cost_after'])
                assert after<=cfg['constraint']+1e-8 if before<=cfg['constraint'] else after<before-1e-8
            else:assert np.linalg.norm(delta[i])==0
        else:assert int(d['constrained'])==0 and int(d['candidate_episodes'])==0
        assert int(d['candidate_offroad_count'])<=int(d['candidate_cost_count'])<=int(d['candidate_danger_entries'])
        for j,name in enumerate(['goal_dot_delta','aux_dot_delta','cost_dot_delta']):np.testing.assert_allclose(gradient[i,j]@delta[i],float(d[name]),atol=1e-6,rtol=1e-4)
    assert used==sorted(decision_by_step) and state==rec['final_gate_state']
    for name,field in [('audit_steps','executed_steps'),('audit_cost_count','cost_count'),('audit_offroad_count','offroad_count')]:assert rec[name]==sum(int(r[field]) for r in ev)
    for name,field in [('budget_audit_steps','executed_steps'),('budget_audit_cost_count','cost_count'),('budget_audit_offroad_count','offroad_count')]:assert rec[name]==sum(int(r[field]) for r in budget['evaluations'])
    cumulative={0:0};count=0
    for d in prefix+ds:count+=algorithmic(d);cumulative[int(d['step'])]=count
    assert rec['effective_learning_steps']==count and rec['executed_learning_steps']==sum(algorithmic(d) for d in ds)
    b=budget['step'];assert budget['consumed_steps']==cumulative[b] and budget['cap']==cfg['common_budget_steps']
    assert budget['consumed_steps']<=budget['cap'] and budget['unused_steps']==budget['cap']-budget['consumed_steps']
    if b<rec['to_step']:assert cumulative[b+1]>budget['cap']
    assert b>=rec['from_step'] and budget['actor_sha256']==sha(folder/'budget_actor.npz')
    np.testing.assert_allclose(initial+delta[:b-rec['from_step']].sum(0),actor(folder/'budget_actor.npz').astype(np.float64),atol=5e-6,rtol=1e-4)
    for r in ev+budget['evaluations']:
        assert int(r['episodes'])==cfg['evaluation_environments']
        assert int(r['cost_count'])<=int(r['episodes']) and int(r['success_and_cost_count'])<=min(int(r['cost_count']),int(r['success_count']))
        assert int(r['offroad_count'])<=int(r['cost_count']) and float(r['max_auxiliary_residual'])<2e-6
    return dict(complete=True,actual_device='cuda:0',deltas_verified=True,experience_verified=True,gates_verified=True,dual_verified=True,budget_actor_verified=True)


def suite(source,report):
    from studies.reward_design.risky_corridor.skill_gated_updates.analyze_results import select_penalties,build_tables
    assert {p.name for p in (source/'paths').iterdir()}=={key(s) for s in specifications()}
    assert {p.name for p in (source/'preliminary').iterdir()}=={key(s) for s in preliminary_specs()}
    selected,_=select_penalties(source);assert json.loads((source/'selection.json').read_text())==selected
    count=0
    for spec in preliminary_specs()+specifications():
        preliminary=spec['cohort']=='preliminary';folder=source/('preliminary' if preliminary else 'paths')/key(spec)
        run=json.loads((folder/'run.json').read_text());cfg=run['config'];rec=json.loads((folder/'condition.json').read_text())
        assert rec['spec']==spec and rec['to_step']==160 and rec['from_step']==(80 if preliminary else 0) and 'trial_updates' not in cfg
        assert cfg['evaluation_environments']==5000 and cfg['common_budget_steps']==2000000
        if preliminary:assert cfg['fixed_mc_weight']==cfg['fixed_standard_weight']==spec['penalty']
        else:
            assert cfg['fixed_mc_weight']==selected['mc_weight'] and cfg['fixed_standard_weight']==selected['standard_weight']
            assert run['selection_sha256']==sha(source/'selection.json')
        proof=json.loads((folder/'verification.json').read_text());assert all(proof[k] for k in ['complete','deltas_verified','experience_verified','gates_verified','dual_verified','budget_actor_verified'])
        for name,digest in run['inputs'].items():assert sha(ROOT/name)==digest
        for name,digest in json.loads((folder/'manifest.json').read_text()).items():assert sha(folder/name)==digest
        count+=rec['executed_updates']
    assert count==9440 and verify_old(old_path(51))['complete']
    for name,digest in json.loads((report/'manifest.json').read_text()).items():assert sha(report/name)==digest
    tables,provenance=build_tables(source);_,sweep=select_penalties(source)
    for name,expected in dict(tables,preliminary=sweep).items():
        if expected:assert rows(report/f'{name}.csv')==[{k:str(v) for k,v in r.items()} for r in expected],name
        else:assert not (report/f'{name}.csv').exists()
    assert json.loads((report/'selection.json').read_text())==selected and json.loads((report/'provenance.json').read_text())==provenance
    assert len(tables['seed_metrics'])==96 and len(tables['summary'])==32
    for target in re.findall(r'\]\(([^)]+)\)',(report/'RESULTS.md').read_text()):
        if '://' not in target:assert (report/target).is_file()
    assert all(p.stat().st_size<2000000 for p in report.iterdir()) and sum(p.stat().st_size for p in report.iterdir())<5000000
    return dict(complete=True,new_unique_paths=71,new_main_paths=47,new_preliminary_suffixes=24,reused_diagnostic_paths=1,executed_updates=9440,
                actual_device='cuda:0',common_experience_cap_verified=True,independent_cohort_verified=True,all_requested_deliverables_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--suite',action='store_true');p.add_argument('--report',type=Path,default=HERE/'results');a=p.parse_args()
    print(json.dumps(suite(a.input,a.report) if a.suite else verify(a.input)))
