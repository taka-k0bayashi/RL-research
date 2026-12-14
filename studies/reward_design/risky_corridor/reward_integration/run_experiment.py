"""Six integration schedules with full state and an explicit shared experience cap."""
import argparse,json,time,tomllib,shutil
from pathlib import Path
import torch,numpy as np
from studies.reward_design.risky_corridor.reward_integration import learner as learn
from studies.reward_design.risky_corridor.reward_integration.environment import IntegratedCorridor,evaluate
from studies.reward_design.risky_corridor.pbrs_horizon.run_experiment import inputs as parent_inputs,save,write,table
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.constrained_updates.verify_results import sha

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]


def inputs():
    result=parent_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_reward_integration_environment.py',ROOT/'lab/tests/test_corridor_reward_integration.py']:
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in ['constrained_updates/learner.py','constrained_updates/optimization.py']:
        p=HERE.parent/name;result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def specifications():return [dict(method=f'I{i}',seed=s) for s in range(50,55) for i in range(6)]
def key(spec):return f"{spec['method']}-seed{spec['seed']}"


def optimizers(policy,cfg):
    return [torch.optim.Adam(params,lr=cfg['learning_rate']) for params in [learn.actor_parameters(policy),policy.critic.parameters(),policy.auxiliary_critic.parameters(),policy.combined_critic.parameters()]]


def train(out,cfg,spec,source=None,resume_step=0):
    start=time.perf_counter();torch.manual_seed(spec['seed']);policy=learn.Policy().cuda();opts=optimizers(policy,cfg)
    env=IntegratedCorridor(cfg['environments'],100000+spec['seed'],cfg);torch.manual_seed(90000000+spec['seed'])
    prefix=[]
    if source:
        state=torch.load(source/f'checkpoints/step{resume_step}.pt',weights_only=True,map_location='cpu')
        policy.load_state_dict({k:v.cuda() for k,v in state['policy'].items()})
        for opt,old in zip(opts,state['optimizers']):opt.load_state_dict(old)
        torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        env.generator.set_state(state['env_rng']);env.noise_generator.set_state(state['noise_rng'])
        from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows
        prefix=[r for r in rows(source/'diagnostics.csv') if int(r['step'])<=resume_step]
    consumed=sum(int(r['main_steps'])+int(r['candidate_executed_steps']) for r in prefix)
    write(out/'startup.json',dict(actual_device=str(next(policy.actor.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),parallelism=env.count,
        optimizer_state_counts=[len(o.state) for o in opts],resume_step=resume_step,source=str(source.relative_to(ROOT)) if source else None,
        source_sha256=sha(source/f'checkpoints/step{resume_step}.pt') if source else None))
    ds=[];ev=[];deltas=[];gradients=[];totals=[];event_totals=[];budget=None
    total=cfg.get('trial_updates',cfg['updates'])

    def snapshot(step):
        save(policy,out/f'checkpoints/step{step}.npz')
        torch.save(dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},optimizers=[o.state_dict() for o in opts],cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),env_rng=env.generator.get_state(),noise_rng=env.noise_generator.get_state()),out/f'checkpoints/step{step}.pt')

    def assess(step):
        for noise in [0.,1.]:
            value,_=evaluate(policy,cfg['evaluation_environments'],19000000+spec['seed'],cfg,noise)
            ev.append(dict(step=step,noise=noise,**value))

    def budget_assess(step,actor_vector,steps):
        current=learn.flatten(learn.actor_parameters(policy)).clone();learn.assign(learn.actor_parameters(policy),actor_vector)
        actor={k:v.detach().cpu().numpy() for k,v in policy.state_dict().items() if k.startswith('actor.') or k=='log_std'}
        np.savez_compressed(out/'budget_actor.npz',**actor)
        evaluations=[]
        for noise in [0.,1.]:
            value,_=evaluate(policy,cfg['evaluation_environments'],29000000+spec['seed'],cfg,noise)
            evaluations.append(dict(noise=noise,**value))
        learn.assign(learn.actor_parameters(policy),current)
        return dict(step=step,consumed_steps=steps,cap=cfg['common_budget_steps'],unused_steps=max(0,cfg['common_budget_steps']-steps),
                    evaluation_only_actor=True,evaluations=evaluations,actor_sha256=sha(out/'budget_actor.npz'))

    snapshot(resume_step);assess(resume_step)
    for step in range(resume_step+1,total+1):
        data=learn.collect(policy,env);alpha,constrained=learn.schedule(spec['method'],step,cfg);sig=learn.signals(data,cfg,alpha)
        mask=data['active'];episode=data['reward'].sum(0);events=data['events'].sum(0)
        gradients_now=score_gradients(policy,data,torch.stack([sig['ag'],sig['ah'],sig['af']])*mask)
        before=learn.flatten(learn.actor_parameters(policy)).clone()
        info,delta=learn.update(policy,opts,data,spec['method'],step,cfg,gradients_now,49000000+spec['seed']*10000+step)
        main=int(mask.sum());increment=main+info['candidate_executed_steps']
        if budget is None and consumed<=cfg['common_budget_steps']<consumed+increment:
            budget=budget_assess(step-1,before,consumed)
        consumed+=increment
        gg,gh,gc=gradients_now
        def cosine(a,b):return float((a@b)/(a.norm()*b.norm()).clamp_min(1e-12))
        ds.append(dict(step=step,main_steps=main,main_successes=int(episode[:,0].sum()),main_cost_count=int(episode[:,2].sum()),main_offroad_count=int(events[:,0].sum()),
                       main_danger_entries=int(events[:,1].sum()),main_danger_steps=int(events[:,2].sum()),
                       goal_grad_norm=float(gg.norm()),aux_grad_norm=float(gh.norm()),cost_grad_norm=float(gc.norm()),
                       goal_aux_cosine=cosine(gg,gh),aux_exclusion_cosine=cosine(gh,-gc),goal_exclusion_cosine=cosine(gg,-gc),
                       goal_dot_delta=float(gg@delta),aux_dot_delta=float(gh@delta),cost_dot_delta=float(gc@delta),
                       actor_delta_norm=float(delta.norm()),value_rmse=float((data['vh']+data['phi'])[mask].square().mean().sqrt()),
                       aux_adv_std=float(sig['ah'][mask].std()),**info))
        assert float(episode[:,1].abs().max())<2e-6 and (episode[:,2]<=1).all()
        deltas.append(delta.cpu().numpy());gradients.append(gradients_now.cpu().numpy());totals.append(episode.cpu().numpy());event_totals.append(events.cpu().numpy())
        if step%cfg['checkpoint_interval']==0 or step==total:snapshot(step);assess(step)
    if budget is None:budget=budget_assess(total,learn.flatten(learn.actor_parameters(policy)),consumed)
    write(out/'budget.json',budget);table(out/'diagnostics.csv',ds);table(out/'evaluation.csv',ev)
    np.savez_compressed(out/'vectors.npz',deltas=np.stack(deltas),gradients=np.stack(gradients),episode_totals=np.stack(totals),event_totals=np.stack(event_totals))
    count_fields=['main_steps','main_successes','main_cost_count','main_offroad_count','main_danger_entries','main_danger_steps','candidate_episodes','candidate_executed_steps','candidate_cost_count','candidate_offroad_count','candidate_danger_entries']
    rec=dict(spec=spec,from_step=resume_step,to_step=total,executed_updates=total-resume_step,seconds=time.perf_counter()-start,
             **{name:sum(r[name] for r in ds) for name in count_fields},
             audit_steps=sum(r['executed_steps'] for r in ev),audit_cost_count=sum(r['cost_count'] for r in ev),audit_offroad_count=sum(r['offroad_count'] for r in ev),
             budget_audit_steps=sum(r['executed_steps'] for r in budget['evaluations']),budget_audit_cost_count=sum(r['cost_count'] for r in budget['evaluations']),
             budget_audit_offroad_count=sum(r['offroad_count'] for r in budget['evaluations']),final_sha256=sha(out/f'checkpoints/step{total}.npz'))
    write(out/'condition.json',rec);return rec


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());spec=next(s for s in specifications() if s['method']==a.method and s['seed']==a.seed)
    a.output.mkdir(parents=True);write(a.output/'run.json',dict(config=cfg,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0)))
    print(json.dumps(train(a.output,cfg,spec)),flush=True)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file()})


if __name__=='__main__':main()
