"""Unclipped episode-mean likelihood-ratio gradients and independent MC references."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from studies.reward_design.risky_corridor.failure_estimation import learner as estimators
from studies.reward_design.risky_corridor.signal_ablation import learner as historic
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import seed_training_rng,table,write
from rl_lab.envs.risky_corridor import RiskyCorridor

ROOT=Path(__file__).resolve().parents[4]
METHODS=['C0','C1','C2','C3','C4','C5']


class AuditCorridor(RiskyCorridor):
    def reset(self,randomize=True):
        super().reset(randomize)
        # Repeat the estimator's128-course allocation in every reference chunk.
        self.course=torch.arange(self.count,device=self.device)%128%len(self.curves)
        self.curvature=torch.tensor(self.curves,device=self.device)[self.course]
        self._geometry()
        return self.observation()


def load(policy,path):
    with np.load(path,allow_pickle=False) as raw:
        policy.load_state_dict({k:torch.as_tensor(raw[k],device='cuda:0') for k in raw.files})


def panel_policies(cfg):
    seed=cfg['gradient_policy_seed'];torch.manual_seed(seed)
    policy=estimators.Policy().to('cuda:0');yield 'initial',copy.deepcopy(policy),dict(updates=0)
    path=ROOT/f'runs/corridor-signal-ablation/train/diagnostics-B1-seed{seed}.csv'
    with path.open() as f:rows=list(csv.DictReader(f))
    first=next(int(r['step']) for r in rows if int(r['failures'])==0)
    actor=torch.optim.Adam(historic.actor_parameters(policy),lr=cfg['learning_rate'])
    critic=torch.optim.Adam(historic.critic_parameters(policy,'B1'),lr=cfg['learning_rate'])
    env=RiskyCorridor(cfg['environments'],'cuda:0',seed+1000)
    seed_training_rng(policy,seed,cfg['training_rng_evaluation_count'])
    for step in range(1,first+1):
        data=historic.collect(policy,env)
        assert int(data['reward'][:,:,2].sum())==int(rows[step-1]['failures'])
        assert np.isclose(float(data['reward'][:,:,0].sum(0).mean()*50),float(rows[step-1]['progress']),rtol=1e-5,atol=1e-5)
        if step==first:yield 'first_zero_before',copy.deepcopy(policy),dict(updates=step-1,first_zero_batch=step)
        historic.update(policy,actor,critic,data,'B1',cfg)
        if step==2:yield 'early_update2',copy.deepcopy(policy),dict(updates=step)
        if step==first:yield 'first_zero_after',copy.deepcopy(policy),dict(updates=step,first_zero_batch=step)
    paths=dict(learned_C0=ROOT/f'runs/corridor-signal-ablation/train/checkpoints/B1-seed{seed}-step120.npz',
        learned_C1=ROOT/f'runs/corridor-failure-estimation/train/checkpoints/dynamic-C1-seed{seed}-step120.npz',
        learned_C4=ROOT/f'runs/corridor-signal-ablation/train/checkpoints/B3-seed{seed}-step120.npz')
    for name,path in paths.items():
        load(policy,path)
        yield name,copy.deepcopy(policy),dict(updates=120,source=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def score_gradients(policy,data,weights):
    """Weights [K,T,N]; sum score terms over time, divide by N, never by active steps."""
    active=data['active'];n=active.shape[1]
    dist=policy.distribution(data['obs'][active])
    logp=dist.log_prob(data['latent'][active]).sum(-1)
    params=estimators.actor_parameters(policy)
    gradients=torch.autograd.grad(logp,params,grad_outputs=weights[:,active]/n,is_grads_batched=True)
    return torch.cat([g.flatten(1) for g in gradients],dim=1).detach()


def estimated_gradients(policy,data,cfg):
    # Frozen values shared across all six estimators. Targets are not trained here.
    settings=dict(cfg,scale_mode='fixed',fixed_scale=1.)
    weights=torch.stack([estimators.signals(data,m,settings)['af'] for m in METHODS])
    return score_gradients(policy,data,weights)


def collect(policy,count,seed):
    torch.manual_seed(seed)
    return historic.collect(policy,AuditCorridor(count,'cuda:0',seed+100000))


def reference(policy,n,chunk,seed,baseline):
    result=None;failures=0
    for offset in range(0,n,chunk):
        count=min(chunk,n-offset);data=collect(policy,count,seed+offset)
        f=data['reward'][:,:,2].sum(0);failures+=int(f.sum())
        w=(f-baseline).expand_as(data['active'])*data['active']
        gradient=score_gradients(policy,data,w[None])[0].double()*count/n
        result=gradient if result is None else result+gradient
    return result.cpu().numpy(),failures


def run(output,cfg,pilot=False):
    begin=time.perf_counter();rows=[];catalog=[]
    # Finish historical replay before audit sampling resets global policy RNG.
    prepared=list(panel_policies(cfg))
    if pilot:prepared=prepared[:1]
    for panel_index,(name,policy,meta) in enumerate(prepared):
        start=time.perf_counter();folder=output/name;folder.mkdir()
        np.savez_compressed(folder/'policy.npz',**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
        base_seed=1000000+panel_index*1000000
        baseline_failures=0
        for offset in range(0,cfg['baseline_episodes'],cfg['reference_chunk']):
            count=min(cfg['reference_chunk'],cfg['baseline_episodes']-offset)
            baseline_failures+=int(collect(policy,count,base_seed+offset)['reward'][:,:,2].sum())
        baseline=baseline_failures/cfg['baseline_episodes']
        references=[];ref_failures=[]
        for rep in range(cfg['reference_replicates']):
            g,f=reference(policy,cfg['reference_episodes'],cfg['reference_chunk'],base_seed+100000+rep*50000,baseline)
            references.append(g);ref_failures.append(f)
        estimates=[];batch_failures=[]
        for batch in range(cfg['estimator_batches']):
            data=collect(policy,cfg['estimator_batch'],base_seed+500000+batch*10)
            estimates.append(estimated_gradients(policy,data,cfg).cpu().numpy())
            batch_failures.append(int(data['reward'][:,:,2].sum()))
        estimates=np.stack(estimates).astype(float);references=np.stack(references).astype(float)
        ref=references.mean(0);ref_norm=np.linalg.norm(ref)
        r=len(references);reference_se=np.sqrt(np.square(references-ref).sum()/(r*(r-1)))
        for index,method in enumerate(METHODS):
            samples=estimates[:,index];mean=samples.mean(0)
            variance=np.square(samples-mean).sum(1).sum()/(len(samples)-1)
            norm=np.linalg.norm(mean);defined=bool(ref_norm>1e-12 and norm>1e-12)
            rows.append(dict(panel=name,method=method,seed=cfg['gradient_policy_seed'],
                estimator_batches=len(samples),estimator_batch=cfg['estimator_batch'],reference_replicates=r,
                reference_episodes_per_replicate=cfg['reference_episodes'],reference_failures=sum(ref_failures),
                baseline_episodes=cfg['baseline_episodes'],baseline_failure_rate=baseline,
                reference_norm=ref_norm,reference_mean_se_norm=reference_se,mean_gradient_norm=norm,
                estimated_bias_norm=np.linalg.norm(mean-ref),variance=variance,estimator_mean_se_norm=np.sqrt(variance/len(samples)),
                combined_mean_difference_se_norm=np.sqrt(variance/len(samples)+reference_se**2),
                cosine=float(mean@ref/(norm*ref_norm)) if defined else 0.,cosine_defined=int(defined),
                zero_failure_estimator_batches=sum(f==0 for f in batch_failures)))
        np.savez_compressed(folder/'gradients.npz',references=references,estimates=estimates,
                            reference_failures=ref_failures,estimator_failures=batch_failures)
        catalog.append(dict(panel=name,**meta,seconds=time.perf_counter()-start,
            actual_device=str(next(policy.actor.parameters()).device),cuda_allocated_bytes=torch.cuda.memory_allocated(0)))
        table(output/'summary.csv',rows);write(output/'panels.json',catalog)
        print(json.dumps(catalog[-1]),flush=True)
    write(output/'timing.json',dict(seconds=time.perf_counter()-begin,panels=len(catalog),pilot=pilot))
