"""E1 goal/cost references, baseline variance and controlled one-update effects."""
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from studies.reward_design.risky_corridor.e1_baselines import learner as learn
from studies.reward_design.risky_corridor.e1_baselines.calibration import collect,calibrate
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients,load
from studies.reward_design.risky_corridor.bootstrap_audit.run_experiment import evaluate
from studies.reward_design.risky_corridor.signal_ablation.run_experiment import append_vectors,save_vectors
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write

ROOT=Path(__file__).resolve().parents[4]
METHODS=['M0','M1','M2','M3','M4','M5']


def cross_dot(refs,penalty=20.):
    g=refs[:,0];j=g-penalty*refs[:,1];r=len(refs)
    return sum(g[i]@j[k] for i in range(r) for k in range(r) if i!=k)/(r*(r-1))


def suppression_gate(refs):
    within=np.einsum('ij,ij->i',refs[:,0],refs[:,0]-20*refs[:,1])
    point=float(cross_dot(refs));r=len(refs)
    jack=np.array([cross_dot(np.delete(refs,i,axis=0)) for i in range(r)])
    se=float(np.sqrt((r-1)/r*np.square(jack-jack.mean()).sum()))
    return dict(reference_cross_dot=point,reference_cross_dot_jackknife_se=se,
        reference_upper_operational_bound=point+2*se,within_replica_dots=within.tolist(),
        suppression_confirmed=bool((within<0).all() and point+2*se<0))


def policies(cfg):
    torch.manual_seed(cfg['gradient_policy_seed']);p=learn.Policy().to('cuda:0')
    yield 'initial',copy.deepcopy(p),dict(source='initial',step=0)
    history=ROOT/'runs/corridor-bootstrap-audit/aligned/train/checkpoints'
    for method,step in [('C1',20),('C1',120),('C4',20),('C4',120),('C5',120)]:
        path=history/f'E1-{method}-seed{cfg["gradient_policy_seed"]}-step{step}.npz'
        load(p,path)
        yield f'{method}_step{step}',copy.deepcopy(p),dict(source=path.relative_to(ROOT).as_posix(),step=step)


def run(output,cfg,pilot=False):
    summaries=[];updates=[];evaluations=[];panels=[];all_gates=[];vectors={}
    prepared=list(policies(cfg))
    if pilot:prepared=prepared[:1]
    for index,(name,policy,meta) in enumerate(prepared):
        start=time.perf_counter();folder=output/name;folder.mkdir()
        base_seed=20000000+index*2000000
        beta,calibration,pairs=calibrate(policy,cfg,base_seed,cfg['diagnostic_calibration_batches'])
        settings=dict(cfg,beta=beta)
        totals=torch.zeros(2,device='cuda:0',dtype=torch.float64)
        for offset in range(0,cfg['baseline_episodes'],cfg['reference_chunk']):
            count=min(cfg['reference_chunk'],cfg['baseline_episodes']-offset)
            data=collect(policy,count,base_seed+100000+offset,cfg['disturbance_sigma'])
            totals+=data['reward'][:,:,[0,2]].sum((0,1)).double()
        baseline=totals/cfg['baseline_episodes'];refs=[];ref_failures=[]
        for rep in range(cfg['reference_replicates']):
            gradient=None;failure_count=0
            for offset in range(0,cfg['reference_episodes'],cfg['reference_chunk']):
                count=min(cfg['reference_chunk'],cfg['reference_episodes']-offset)
                data=collect(policy,count,base_seed+200000+rep*50000+offset,cfg['disturbance_sigma'])
                total=data['reward'][:,:,[0,2]].sum(0)
                weights=(total-baseline).T[:,None,:].expand(2,128,count)*data['active'][None]
                g=score_gradients(policy,data,weights).double()*count/cfg['reference_episodes']
                gradient=g if gradient is None else gradient+g;failure_count+=int(total[:,1].sum())
            refs.append(gradient.cpu().numpy());ref_failures.append(failure_count)
        estimates=[];sample_failures=[]
        for batch in range(cfg['estimator_batches']):
            data=collect(policy,cfg['estimator_batch'],base_seed+800000+batch*13,cfg['disturbance_sigma'])
            sigs=[learn.signals(data,m,settings) for m in METHODS]
            # Last two rows are goal GAE and unbiased goal MC with frozen state baseline.
            goal_mc=sigs[0]['rg']-data['vg']
            weights=torch.stack([s['af'] for s in sigs]+[sigs[0]['ag'],goal_mc*data['active']])
            estimates.append(score_gradients(policy,data,weights).cpu().numpy())
            sample_failures.append(int(data['reward'][:,:,2].sum()))
        refs=np.stack(refs);est=np.stack(estimates).astype(float)
        ref_mean=refs.mean(0);gG,gF=ref_mean;gJ=gG-20*gF
        gate=suppression_gate(refs);all_gates.append(dict(panel=name,**gate))
        fse=np.sqrt(np.square(refs[:,1]-gF).sum()/(len(refs)*(len(refs)-1)))
        for i,method in enumerate(METHODS):
            samples=est[:,i];mean=samples.mean(0);variance=np.square(samples-mean).sum()/(len(samples)-1)
            predicted_J=est[:,6].mean(0)-20*mean
            norm=np.linalg.norm(mean)*np.linalg.norm(gF)
            summaries.append(dict(panel=name,method=method,beta=beta if method=='M4' else (.5 if method=='M3' else (1. if method=='M0' else 0.)),
                reference_goal_norm=np.linalg.norm(gG),reference_failure_norm=np.linalg.norm(gF),reference_failure_mean_se=fse,
                estimated_bias_norm=np.linalg.norm(mean-gF),variance=variance,estimator_mean_se=np.sqrt(variance/len(samples)),
                cosine=float(mean@gF/norm) if norm>1e-20 else 0.,cosine_defined=int(norm>1e-20),
                reference_goal_dot_combined=float(gG@gJ),estimated_goal_dot_combined=float(gG@predicted_J),
                reference_failures=sum(ref_failures),zero_failure_batches=sum(f==0 for f in sample_failures),
                reference_cross_dot=gate['reference_cross_dot'],reference_upper_bound=gate['reference_upper_operational_bound']))
        # Separate PPO update experiment: common data, fresh Adam, no use of evaluation samples for beta.
        data=collect(policy,cfg['environments'],base_seed+1200000,cfg['disturbance_sigma'])
        before={noise:evaluate(policy,cfg['evaluation_environments'],base_seed+1300000,cfg['disturbance_sigma'],noise) for noise in [0.,1.]}
        local_goals=score_gradients(policy,data,torch.stack([
            (data['reward'][:,:,0].sum(0)-baseline[0]).expand_as(data['active'])*data['active'],
            (data['reward'][:,:,2].sum(0)-baseline[1]).expand_as(data['active'])*data['active']])).cpu().numpy()
        for method in METHODS:
            candidate=copy.deepcopy(policy)
            a=torch.optim.Adam(learn.actor_parameters(candidate),lr=cfg['learning_rate'])
            c=torch.optim.Adam(learn.critic_parameters(candidate,method),lr=cfg['learning_rate'])
            torch.manual_seed(base_seed+1400000)
            stats,delta,grads=learn.update(candidate,a,c,data,method,settings,capture=True)
            append_vectors(vectors,delta,grads)
            d=delta.cpu().numpy();stats.update(reference_goal_dot_adam=float(gG@d),local_mc_goal_dot_adam=float(local_goals[0]@d),
                reference_combined_dot_adam=float(gJ@d),adam_state='fresh_zero_moments')
            updates.append(dict(panel=name,method=method,beta=beta,**stats))
            for noise in [0.,1.]:
                after=evaluate(candidate,cfg['evaluation_environments'],base_seed+1300000,cfg['disturbance_sigma'],noise)
                evaluations.append(dict(panel=name,method=method,noise=noise,episodes=cfg['evaluation_environments'],
                    before_progress=before[noise]['progress'],after_progress=after['progress'],delta_progress=after['progress']-before[noise]['progress'],
                    before_failure=before[noise]['failure'],after_failure=after['failure'],delta_failure=after['failure']-before[noise]['failure']))
        np.savez_compressed(folder/'gradients.npz',references=refs,estimates=est,calibration=pairs,reference_failures=ref_failures,estimator_failures=sample_failures)
        np.savez_compressed(folder/'policy.npz',**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
        panels.append(dict(panel=name,**meta,beta=beta,**calibration,seconds=time.perf_counter()-start,
            device=str(next(policy.actor.parameters()).device),cuda_allocated_bytes=torch.cuda.memory_allocated(0)))
        table(output/'gradient_summary.csv',summaries);table(output/'updates.csv',updates);table(output/'independent_evaluation.csv',evaluations)
        write(output/'panels.json',panels);write(output/'gate.json',dict(conditional_comparison_authorized=any(g['suppression_confirmed'] for g in all_gates),
            rule='all4_within_negative_and_cross_point_plus2_jackknife_se_negative',panels=all_gates,pilot=pilot))
        print(json.dumps(panels[-1]),flush=True)
    save_vectors(output/'update_vectors.npz',vectors)
