"""PBRS bootstrap mechanism: existing controls, four new estimators, shared panels."""
import argparse,json,tomllib,time,copy
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.pbrs_mechanism import learner as learn
from studies.reward_design.risky_corridor.sparse_shaping.environment import evaluate
from studies.reward_design.risky_corridor.sparse_shaping.run_experiment import inputs as parent_inputs
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import write
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import load,score_gradients
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows,sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def inputs():
    result=parent_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_pbrs_mechanism.py']:result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def history(method,seed):
    return ROOT/'runs/corridor-sparse-shaping/paths'/f"{'S0-w0' if method=='P0' else 'S2-w2'}-seed{seed}"


def optimizers(policy,cfg):
    return (torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate']),
        torch.optim.Adam([*policy.critic.parameters(),*policy.auxiliary_critic.parameters()],lr=cfg['learning_rate']))


def save(policy,path):
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})


def train(out,cfg,method,seed):
    start=time.perf_counter();torch.manual_seed(seed);policy=learn.Policy().cuda();actor,critic=optimizers(policy,cfg)
    env=learn.PotentialCorridor(cfg['environments'],100000+seed,'S2',cfg);torch.manual_seed(90000000+seed)
    write(out/'startup.json',dict(actual_device=str(next(policy.actor.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),parallelism=env.count,actor_optimizer_states=len(actor.state),critic_optimizer_states=len(critic.state)))
    ds=[];ev=[];deltas=[];episodes=[];total=cfg.get('trial_updates',160)
    def assess(step):
        for noise in [0.,1.]:ev.append(dict(step=step,noise=noise,**evaluate(policy,cfg['evaluation_environments'],19000000+seed,'S2',cfg,noise)))
    save(policy,out/'checkpoints/step0.npz');assess(0)
    for step in range(1,total+1):
        data=learn.collect(policy,env);alpha=2. if step<=cfg['updates'] else 0.
        summary,delta=learn.update(policy,actor,critic,data,method,cfg,alpha)
        totals=data['reward'].sum(0);assert float(totals[:,1].abs().max())<2e-6
        ds.append(dict(step=step,main_steps=int(data['active'].sum()),main_successes=int(totals[:,0].sum()),main_failures=int(totals[:,2].sum()),**summary))
        deltas.append(delta.cpu().numpy());episodes.append(totals.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:save(policy,out/f'checkpoints/step{step}.npz');assess(step)
    table(out/'diagnostics.csv',ds);table(out/'evaluation.csv',ev);np.savez_compressed(out/'vectors.npz',deltas=np.stack(deltas),episode_totals=np.stack(episodes))
    rec=dict(method=method,seed=seed,updates=total,main_steps=sum(r['main_steps'] for r in ds),main_failures=sum(r['main_failures'] for r in ds),main_successes=sum(r['main_successes'] for r in ds),
        audit_steps=sum(r['executed_steps'] for r in ev),audit_failures=sum(r['failure_count'] for r in ev),seconds=time.perf_counter()-start,final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',rec);return rec


def panel(out,cfg,seed,step):
    start=time.perf_counter();torch.manual_seed(seed);policy=learn.Policy().cuda();source=history('P1',seed)/f'checkpoints/step{step}.npz';load(policy,source)
    torch.manual_seed(21000000+seed+step*1000);data=learn.collect(policy,learn.PotentialCorridor(128,22000000+seed+step*1000,'S2',cfg))
    original=learn.flatten(learn.actor_parameters(policy));allgrad=[];allppo=[];alldelta=[];summaries=[];evaluations=[]
    before=evaluate(policy,cfg['panel_evaluation_environments'],23000000+seed+step*1000,'S2',cfg,1.)
    for method in ['P0','P1','P2','P3','P4','P5']:
        sig=learn.signals(data,method,cfg);mask=data['active']
        weights=torch.stack([sig['ag'],sig['ah']])*mask
        grads=score_gradients(policy,data,weights)
        # PPO first-epoch gradient uses valid-step mean and batch normalization.
        ppo=grads*(128/int(mask.sum()))/sig['scale']
        branch=copy.deepcopy(policy);actor,critic=optimizers(branch,cfg)
        torch.manual_seed(24000000+seed+step*1000)
        stats,delta=learn.update(branch,actor,critic,data,method,cfg)
        assert torch.equal(original,learn.flatten(learn.actor_parameters(policy)))
        goal,aux=grads;combined=goal+2*aux
        cosine=float((goal@aux)/(goal.norm()*aux.norm()).clamp_min(1e-20))
        summaries.append(dict(seed=seed,source_step=step,method=method,main_successes=int(data['reward'][:,:,0].sum()),
            goal_grad_norm=float(goal.norm()),aux_grad_norm=float(aux.norm()),cosine=cosine,
            goal_dot_combined=float(goal@combined),goal_dot_delta=float(goal@delta),aux_dot_delta=float(aux@delta),
            unweighted_aux_advantage_mean=float(sig['ah'][mask].mean()),unweighted_aux_advantage_std=float(sig['ah'][mask].std()),**stats))
        after=evaluate(branch,cfg['panel_evaluation_environments'],23000000+seed+step*1000,'S2',cfg,1.)
        evaluations.append(dict(seed=seed,source_step=step,method=method,before_success=before['success'],after_success=after['success'],before_failure=before['failure'],after_failure=after['failure'],executed_steps=after['executed_steps'],failures=after['failure_count']))
        allgrad.append(grads.cpu().numpy());allppo.append(ppo.cpu().numpy());alldelta.append(delta.cpu().numpy())
    np.testing.assert_array_equal(alldelta[0],alldelta[5])
    table(out/'gradients.csv',summaries);table(out/'one_update.csv',evaluations)
    np.savez_compressed(out/'vectors.npz',gradients=np.stack(allgrad),ppo_gradients=np.stack(allppo),deltas=np.stack(alldelta))
    write(out/'condition.json',dict(seed=seed,source_step=step,source=str(source.relative_to(ROOT)),source_sha256=sha(source),branches=6,optimizer_initialization='identical_empty_Adam_not_historical_replay',
        collect_steps=int(data['active'].sum()),collect_failures=int(data['reward'][:,:,2].sum()),before_evaluation=before,
        after_steps=sum(r['executed_steps'] for r in evaluations),after_failures=sum(r['failures'] for r in evaluations),seconds=time.perf_counter()-start))


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','panel'],default='train');p.add_argument('--method',choices=['P1','P2','P3','P4','P5'],default='P2')
    p.add_argument('--seed',type=int,default=30);p.add_argument('--step',type=int,default=0);p.add_argument('--trial-updates',type=int);p.add_argument('--evaluation-count',type=int);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());a.output.mkdir(parents=True)
    if a.trial_updates:cfg['trial_updates']=a.trial_updates
    if a.evaluation_count:cfg['evaluation_environments']=cfg['panel_evaluation_environments']=a.evaluation_count
    write(a.output/'run.json',dict(mode=a.mode,config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0)))
    if a.mode=='train':print(json.dumps(train(a.output,cfg,a.method,a.seed)),flush=True)
    else:panel(a.output,cfg,a.seed,a.step)
    write(a.output/'manifest.json',{f.relative_to(a.output).as_posix():sha(f) for f in a.output.rglob('*') if f.is_file()})


if __name__=='__main__':main()
