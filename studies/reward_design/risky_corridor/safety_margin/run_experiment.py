"""Safety margins and skill-gated standard PPO, with independent confirmation."""
import argparse,copy,json,time,tomllib
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.safety_margin import learner as learn
from studies.reward_design.risky_corridor.reward_integration.run_experiment import inputs as parent_inputs,optimizers,save,write,table
from studies.reward_design.risky_corridor.reward_integration.environment import IntegratedCorridor,evaluate
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha,rows

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
COUNT_FIELDS=['main_steps','main_successes','main_cost_count','main_offroad_count','main_danger_entries','main_danger_steps',
              'candidate_episodes','candidate_executed_steps','candidate_cost_count','candidate_offroad_count','candidate_danger_entries',
              'decision_episodes','decision_executed_steps','decision_cost_count','decision_offroad_count','decision_danger_entries']


def inputs():
    from studies.reward_design.risky_corridor.skill_gated_updates.run_experiment import inputs as inherited
    result=inherited()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_safety_margin.py']:
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def specifications(methods=None):
    return [dict(method=m,seed=s,cohort='confirmation') for s in range(80,90) for m in (methods or ['T0','T4'])]


def preliminary_specs():
    return [dict(method=f'T{i}',seed=s,cohort='preliminary') for s in range(70,75) for i in range(1,5)]


def key(spec):return f"{spec['method']}-seed{spec['seed']}"


def old_path(seed,method='J5'):return ROOT/f'runs/corridor-skill-gated-updates/paths/{method}-seed{seed}'


def configured(method):
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    cfg.update(dual_target={'T1':.12,'T2':.10}.get(method,.15),fixed_mc_weight=1.,fixed_standard_weight=1.)
    return cfg


def algorithmic(d):return int(d['main_steps'])+int(d['candidate_executed_steps'])+int(d.get('decision_executed_steps',0))


def train(out,cfg,spec,source=None,resume_step=0):
    start=time.perf_counter();torch.manual_seed(spec['seed']);policy=learn.Policy().cuda();opts=optimizers(policy,cfg)
    env=IntegratedCorridor(cfg['environments'],100000+spec['seed'],cfg);torch.manual_seed(90000000+spec['seed'])
    prefix=[];state=learn.initial_state(spec['method'],cfg)
    if source:
        saved=torch.load(source/f'checkpoints/step{resume_step}.pt',weights_only=True,map_location='cpu')
        policy.load_state_dict({k:v.cuda() for k,v in saved['policy'].items()})
        for opt,previous in zip(opts,saved['optimizers']):opt.load_state_dict(previous)
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng']);env.generator.set_state(saved['env_rng']);env.noise_generator.set_state(saved['noise_rng'])
        prefix=[d for d in rows(source/'diagnostics.csv') if int(d['step'])<=resume_step]
        state=copy.deepcopy(saved.get('gate_state',learn.initial_state(spec['method'],cfg,sum(int(d['main_successes']) for d in prefix))))
    initial_state=copy.deepcopy(state);consumed=sum(algorithmic(d) for d in prefix)
    write(out/'startup.json',dict(actual_device=str(next(policy.actor.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),parallelism=env.count,
          optimizer_state_counts=[len(o.state) for o in opts],resume_step=resume_step,gate_state=initial_state,source=str(source.relative_to(ROOT)) if source else None,
          source_sha256=sha(source/f'checkpoints/step{resume_step}.pt') if source else None))
    ds=[];ev=[];decisions=[];deltas=[];gradients=[];totals=[];events_all=[];budget=None;total=cfg.get('trial_updates',cfg['updates'])

    def snapshot(step):
        save(policy,out/f'checkpoints/step{step}.npz')
        torch.save(dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},optimizers=[o.state_dict() for o in opts],cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),env_rng=env.generator.get_state(),noise_rng=env.noise_generator.get_state(),gate_state=copy.deepcopy(state)),out/f'checkpoints/step{step}.pt')

    audit_seed=(55000000 if spec['cohort']=='preliminary' else 59000000)+spec['seed']
    def assess(step):
        for noise in [0.,1.]:
            value,_=evaluate(policy,cfg['evaluation_environments'],audit_seed,cfg,noise);ev.append(dict(step=step,noise=noise,**value))

    def budget_assess(step,vector,count):
        current=learn.flatten(learn.actor_parameters(policy)).clone();learn.assign(learn.actor_parameters(policy),vector)
        np.savez_compressed(out/'budget_actor.npz',**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items() if k.startswith('actor.') or k=='log_std'})
        values=[]
        for noise in [0.,1.]:
            value,_=evaluate(policy,cfg['evaluation_environments'],69000000+spec['seed'],cfg,noise);values.append(dict(noise=noise,**value))
        learn.assign(learn.actor_parameters(policy),current)
        return dict(step=step,consumed_steps=count,cap=cfg['common_budget_steps'],unused_steps=cfg['common_budget_steps']-count,
                    evaluation_only_actor=True,evaluations=values,actor_sha256=sha(out/'budget_actor.npz'))

    snapshot(resume_step);assess(resume_step)
    for step in range(resume_step+1,total+1):
        seen_before=state['seen_successes'];decision=learn.advance(policy,spec['method'],step-1,state,cfg,spec['seed'])
        alpha,mode=learn.controls(spec['method'],step,state,cfg);initialized_before=state['composite_initialized']
        learn.initialize_composite(policy,opts,state,mode)
        initialized_now=int(state['composite_initialized'] and not initialized_before)
        data=learn.collect(policy,env);sig=learn.signals(data,cfg,alpha);mask=data['active'];episode=data['reward'].sum(0);events=data['events'].sum(0)
        grad=score_gradients(policy,data,torch.stack([sig['ag'],sig['ah'],sig['af']])*mask);before=learn.flatten(learn.actor_parameters(policy)).clone()
        info,delta=learn.update(policy,opts,data,spec['method'],step,state,cfg,grad,49000000+spec['seed']*10000+step)
        counts=dict(decision_episodes=0,decision_executed_steps=0,decision_cost_count=0,decision_offroad_count=0,decision_danger_entries=0)
        if decision:
            decisions.append(decision)
            counts={f'decision_{name}':decision[name] for name in ['episodes','executed_steps','cost_count','offroad_count','danger_entries']}
        main=int(mask.sum());increment=main+info['candidate_executed_steps']+counts['decision_executed_steps']
        if budget is None and consumed<=cfg['common_budget_steps']<consumed+increment:budget=budget_assess(step-1,before,consumed)
        consumed+=increment;state['seen_successes']+=int(episode[:,0].sum())
        gg,gh,gc=grad
        def cosine(a,b):return float((a@b)/(a.norm()*b.norm()).clamp_min(1e-12))
        ds.append(dict(step=step,main_steps=main,main_successes=int(episode[:,0].sum()),main_cost_count=int(episode[:,2].sum()),main_offroad_count=int(events[:,0].sum()),
          main_danger_entries=int(events[:,1].sum()),main_danger_steps=int(events[:,2].sum()),seen_successes_before=seen_before,seen_successes_after=state['seen_successes'],
          remove_step=-1 if state['remove_step'] is None else state['remove_step'],ready_step=-1 if state['ready_step'] is None else state['ready_step'],composite_initialized_now=initialized_now,
          goal_grad_norm=float(gg.norm()),aux_grad_norm=float(gh.norm()),cost_grad_norm=float(gc.norm()),goal_aux_cosine=cosine(gg,gh),aux_exclusion_cosine=cosine(gh,-gc),goal_exclusion_cosine=cosine(gg,-gc),
          goal_dot_delta=float(gg@delta),aux_dot_delta=float(gh@delta),cost_dot_delta=float(gc@delta),actor_delta_norm=float(delta.norm()),value_rmse=float((data['vh']+data['phi'])[mask].square().mean().sqrt()),
          aux_adv_std=float(sig['ah'][mask].std()),**counts,**info))
        assert float(episode[:,1].abs().max())<2e-6 and (episode[:,2]<=1).all()
        deltas.append(delta.cpu().numpy());gradients.append(grad.cpu().numpy());totals.append(episode.cpu().numpy());events_all.append(events.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:snapshot(step);assess(step)
    if budget is None:budget=budget_assess(total,learn.flatten(learn.actor_parameters(policy)),consumed)
    write(out/'budget.json',budget);table(out/'diagnostics.csv',ds);table(out/'evaluation.csv',ev)
    if decisions:table(out/'decisions.csv',decisions)
    np.savez_compressed(out/'vectors.npz',deltas=np.stack(deltas),gradients=np.stack(gradients),episode_totals=np.stack(totals),event_totals=np.stack(events_all))
    rec=dict(spec=spec,from_step=resume_step,to_step=total,executed_updates=total-resume_step,seconds=time.perf_counter()-start,final_gate_state=state,
         **{name:sum(d[name] for d in ds) for name in COUNT_FIELDS},
         effective_learning_steps=consumed,executed_learning_steps=sum(algorithmic(d) for d in ds),
         audit_steps=sum(r['executed_steps'] for r in ev),audit_cost_count=sum(r['cost_count'] for r in ev),audit_offroad_count=sum(r['offroad_count'] for r in ev),
         budget_audit_steps=sum(r['executed_steps'] for r in budget['evaluations']),budget_audit_cost_count=sum(r['cost_count'] for r in budget['evaluations']),budget_audit_offroad_count=sum(r['offroad_count'] for r in budget['evaluations']),
         final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',rec);return rec


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--resume-step',type=int,default=0)
    p.add_argument('--trial-updates',type=int);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);cfg=configured(a.method)
    if a.trial_updates:cfg.update(trial_updates=a.trial_updates,evaluation_environments=128)
    spec=dict(method=a.method,seed=a.seed,cohort='pilot' if a.pilot else 'preliminary' if a.source else 'confirmation')
    a.output.mkdir(parents=True);write(a.output/'run.json',dict(config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0)))
    print(json.dumps(train(a.output,cfg,spec,a.source,a.resume_step)),flush=True)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file()})


if __name__=='__main__':main()
