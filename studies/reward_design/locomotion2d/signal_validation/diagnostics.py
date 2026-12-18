import csv,json,time
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.gradient_estimators.estimators import rewards,returns_to_go,inputs,METRICS
from studies.reward_design.locomotion2d.multiterrain_ablation.learner import create,snapshot,load,full_equal
from studies.reward_design.locomotion2d.protected_directions.direction import flatten,assign,actor_parameters
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.adaptive_experience.paths import canonical_path
from studies.reward_design.locomotion2d.robust_efficiency.evaluate import evaluate
from studies.reward_design.locomotion2d.n_confirmation.analyze import verify_evaluation


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def time_baseline(traces):
    total=np.zeros((500,3));count=np.zeros(500,dtype=int)
    for trace in traces:
        rtg=returns_to_go(rewards(trace));total[:len(rtg)]+=rtg;count[:len(rtg)]+=1
    assert np.all(count>0)
    return total/count[:,None],count


def baseline_job(seed,case,out,episodes=128):
    started=time.perf_counter();out=canonical_path(out);out.mkdir(parents=True,exist_ok=False)
    p,opt,cfg,parent=create(seed);anchor=snapshot(p,opt)
    source=ROOT/'runs/locomotion2d-multiterrain-ablation/main/gradient'/f'seed{seed}'
    hashes={str(parent.relative_to(ROOT)):sha(parent)};meta={}
    def trace(panel,index):
        folder=source/f'panel{panel}'/case;path=folder/f'episode{index}.npz'
        if panel not in meta:
            meta[panel]=read(folder/'result.json');hashes[str((folder/'result.json').relative_to(ROOT))]=sha(folder/'result.json')
        assert sha(path)==meta[panel]['traces'][path.name];hashes[str(path.relative_to(ROOT))]=sha(path)
        with np.load(path) as data:return {k:data[k] for k in data.files}
    baseline,count=time_baseline([trace(0,i) for i in range(128,256)])
    np.savez_compressed(out/'baseline.npz',baseline=baseline,count=count)
    params=actor_parameters(p);dimensions=sum(x.numel() for x in params);panels=[]
    for panel in [0,1]:
        gradients=np.zeros((episodes,3,dimensions))
        for i in range(episodes):
            t=trace(panel,i);weights=returns_to_go(rewards(t))-baseline[:len(t['features'])]
            obs=inputs(p,t)[:,:30];actions=torch.tensor(t['action'],device='cuda',dtype=torch.float32)
            logp=p.distribution(obs).log_prob(actions).double().sum(-1)
            for metric in range(3):
                objective=(logp*torch.tensor(weights[:,metric].copy(),device='cuda')).sum()
                gradient=flatten(torch.autograd.grad(objective,params,retain_graph=metric<2)).detach()
                gradients[i,metric]=gradient.cpu().numpy()
        assert np.isfinite(gradients).all()
        path=out/f'panel{panel}.npz';np.savez_compressed(path,gradients=gradients)
        panels.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    assert full_equal(anchor,snapshot(p,opt))
    result=dict(passed=True,seed=seed,case=case,episodes=episodes,panels=panels,inputs=hashes,
        baseline_sha256=sha(out/'baseline.npz'),baseline_fit_episodes=128,B_used_for_baseline=False,
        conditional_on_survival=True,actual_device=str(next(p.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),actor_optimizer_RNG_unchanged=True,new_physical_steps=0,
        new_actor_updates=0,seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result


def direction(seed,damping):
    path=ROOT/'studies/reward_design/locomotion2d/gradient_crossfit/results/replay_checks.csv'
    record=next(r for r in csv.DictReader(path.open()) if int(r['seed'])==seed and float(r['damping'])==damping)
    file=ROOT/record['update'];assert sha(file)==record['sha256']
    with np.load(file) as data:u=data['delta'].copy()
    return u,record


def finite_job(seed,case,damping,out,episodes=32,hs=(1.,.5,.25,.125)):
    started=time.perf_counter();out=canonical_path(out);out.mkdir(parents=True,exist_ok=False)
    p,opt,cfg,parent=create(seed);anchor=snapshot(p,opt);params=actor_parameters(p);theta=flatten(params).detach().clone()
    u,record=direction(seed,damping);u=torch.tensor(u,device='cuda',dtype=theta.dtype)
    assert u.shape==theta.shape and torch.isfinite(u).all()
    panel=1510000000+seed*100000 # independent of A/B; common across signs, h and damping
    rows=[];physical_steps=0;audits=[]
    for h in hs:
        pair=[]
        for sign in [-1,1]:
            load(p,opt,anchor);assign(params,theta+sign*h*u)
            folder=out/f'h{h:g}-sign{sign}'
            result=evaluate(p,cfg,panel,case,folder,episodes)
            verified=verify_evaluation(folder/'result.json',episodes);assert result==verified
            physical_steps+=result['physical_steps']
            pair.append(np.array([[x['goal_fraction'],float(x['fall']),x['work']] for x in result['rows']]))
            audits.append(dict(h=h,sign=sign,result=str((folder/'result.json').relative_to(ROOT)),sha256=sha(folder/'result.json')))
        differences=(pair[1]-pair[0])/(2*h)
        for m,metric in enumerate(METRICS):
            derivative=float(differences[:,m].mean());se=float(differences[:,m].std(ddof=1)/np.sqrt(episodes))
            rows.append(dict(seed=seed,case=case,damping=damping,h=h,metric=metric,episodes=episodes,
                derivative=derivative,SE=se,low=derivative-1.96*se,high=derivative+1.96*se,
                plus_mean=float(pair[1][:,m].mean()),minus_mean=float(pair[0][:,m].mean())))
    load(p,opt,anchor);assert full_equal(anchor,snapshot(p,opt))
    result=dict(passed=True,seed=seed,case=case,damping=damping,episodes=episodes,hs=list(hs),rows=rows,
        audits=audits,physical_steps=physical_steps,actual_device=str(next(p.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),
        direction=record,panel=panel,common_random_numbers=True,actor_optimizer_RNG_unchanged=True,
        new_actor_updates=0,seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result
