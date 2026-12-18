import json,time
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.signal_validation.diagnostics import read,direction,METRICS
from studies.reward_design.locomotion2d.gradient_estimators.estimators import rewards,inputs
from studies.reward_design.locomotion2d.multiterrain_ablation.learner import create,snapshot,load,full_equal
from studies.reward_design.locomotion2d.protected_directions.direction import flatten,assign,actor_parameters
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.adaptive_experience.paths import canonical_path

HS=[1.,.5,.25,.125]
SIZES=[16,64,128,256]


def log_probability(policy,obs,actions):
    # Preserve float32 policy forward/normalization; accumulate Gaussian logs in float64.
    distribution=policy.distribution(obs)
    mean=distribution.loc.double();scale=distribution.scale.double()
    return (-.5*((actions.double()-mean)/scale).square()-scale.log()-.5*np.log(2*np.pi)).sum(-1)


def weight_diagnostics(logw):
    assert np.isfinite(logw).all()
    shifted=np.exp(logw-logw.max());total=shifted.sum()
    log_mean=float(logw.max()+np.log(total/len(logw)))
    variance=shifted.var(ddof=1)
    log_variance=float(2*logw.max()+np.log(variance)) if variance>0 else None
    return dict(ESS=float(total*total/np.square(shifted).sum()),max_normalized_weight=float(shifted.max()/total),
        min_log_weight=float(logw.min()),max_log_weight=float(logw.max()),log_mean_weight=log_mean,
        weight_mean=float(np.exp(log_mean)),max_weight=float(np.exp(logw.max())),
        sample_weight_variance=(float(np.exp(log_variance)) if log_variance is not None and log_variance<700 else (0. if log_variance is None else None)),
        log_sample_weight_variance=log_variance,log_weight_std=float(logw.std(ddof=1)))


def job(seed,case,out,episodes=256):
    assert episodes in [16,256]
    out=canonical_path(out);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    p,opt,cfg,parent=create(seed);anchor=snapshot(p,opt);params=actor_parameters(p);theta=flatten(params).detach().clone()
    source=ROOT/'runs/locomotion2d-multiterrain-ablation/main/gradient'/f'seed{seed}'
    history=read(source/'result.json');assert history['source_sha256']==sha(parent)
    hashes={str(parent.relative_to(ROOT)):sha(parent)};manifests={}
    def trace(panel,index):
        folder=source/f'panel{panel}'/case;path=folder/f'episode{index}.npz'
        if panel not in manifests:
            manifests[panel]=read(folder/'result.json');hashes[str((folder/'result.json').relative_to(ROOT))]=sha(folder/'result.json')
        assert sha(path)==manifests[panel]['traces'][path.name];hashes[str(path.relative_to(ROOT))]=sha(path)
        with np.load(path) as data:return {k:data[k] for k in data.files}
    directions=[];records=[]
    for damping in [.01,.1,1.]:
        u,record=direction(seed,damping);directions.append(u);records.append(record)
    U=np.stack(directions);unit=torch.tensor(U,device='cuda',dtype=theta.dtype)
    fitting_indices=list(range(128,256))
    Ctotals=[];Cprojection=[]
    # C is exactly O5's independent fit pool. O0 may use its full scores at the same total budget.
    for index in fitting_indices:
        t=trace(0,index);obs=inputs(p,t)[:,:30];actions=torch.tensor(t['action'],device='cuda',dtype=torch.float32)
        score=flatten(torch.autograd.grad(log_probability(p,obs,actions).sum(),params)).detach().cpu().numpy().astype(np.float64)
        Cprojection.append(U@score);Ctotals.append(rewards(t).sum(0))
    Cprojection=np.stack(Cprojection);Ctotals=np.stack(Ctotals);fixed_baseline=Ctotals.mean(0)
    logratios=np.zeros((episodes,3,4,2));totals=np.zeros((episodes,3));small=np.zeros((min(16,episodes),3))
    direct_score=np.zeros_like(small)
    for index in range(episodes):
        t=trace(1,index);obs=inputs(p,t)[:,:30];actions=torch.tensor(t['action'],device='cuda',dtype=torch.float32)
        totals[index]=rewards(t).sum(0)
        with torch.no_grad():base_logp=log_probability(p,obs,actions).detach()
        for d in range(3):
            for j,h in enumerate(HS):
                for k,sign in enumerate([-1,1]):
                    assign(params,theta+sign*h*unit[d])
                    with torch.no_grad():logratios[index,d,j,k]=float((log_probability(p,obs,actions)-base_logp).sum().item())
            if index<len(small):
                lp=[];h=.001
                for sign in [-1,1]:
                    assign(params,theta+sign*h*unit[d])
                    with torch.no_grad():lp.append(float((log_probability(p,obs,actions)-base_logp).sum().item()))
                small[index,d]=(lp[1]-lp[0])/(2*h)
        assign(params,theta)
        if index<len(small):
            score=flatten(torch.autograd.grad(log_probability(p,obs,actions).sum(),params)).detach().cpu().numpy().astype(np.float64)
            direct_score[index]=U@score
    load(p,opt,anchor);assert full_equal(anchor,snapshot(p,opt))
    # No clipping or self-normalization: unstable ordinary IS must remain visible.
    assert np.isfinite(logratios).all() and float(logratios.max())<700
    weights=np.exp(logratios);assert np.isfinite(weights).all()
    scorefile=source/'panel1'/case/'scores.npz'
    record=next(x for x in history['score_files'] if ROOT/x['path']==scorefile)
    assert sha(scorefile)==record['sha256'];hashes[str(scorefile.relative_to(ROOT))]=sha(scorefile)
    with np.load(scorefile) as data:Bprojection=data['scores'][:episodes]@U.T
    derivative_error=float(np.linalg.norm(small-direct_score)/max(np.linalg.norm(direct_score),1e-10))
    assert derivative_error<.08
    np.savez_compressed(out/'samples.npz',logratios=logratios,weights=weights,totals=totals,
        Cprojection=Cprojection,Ctotals=Ctotals,Bprojection=Bprojection,fixed_baseline=fixed_baseline,
        small_log_derivative=small,direct_score=direct_score)
    result=dict(passed=True,seed=seed,case=case,episodes=episodes,actual_device=str(next(p.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),input_hashes=hashes,directions=records,
        samples_sha256=sha(out/'samples.npz'),source_states_restored=True,new_training_steps=0,new_physical_steps=0,
        baseline_fit_indices=fitting_indices,baseline_panel=0,IS_evaluation_panel=1,
        small_h=.001,small_h_relative_score_error=derivative_error,ordinary_unclipped_IS=True,
        logprob_accumulation='float64; original float32 policy',seconds=time.perf_counter()-start)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result
