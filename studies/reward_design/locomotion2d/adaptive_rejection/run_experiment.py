"""Rejection-history feedback from frozen qualified A2 sources; exploratory paired study."""
import argparse,json,random,time,tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from .controller import Feedback,kl_stopped_update
from studies.reward_design.locomotion2d.performance_protection.learner import stream,snapshot,load,feasible,margin_weight
from studies.reward_design.locomotion2d.performance_protection.run_experiment import inputs as inherited_inputs,sha

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
RAW=ROOT/'runs/locomotion2d-adaptive-rejection'


def rules():return tomllib.loads((HERE/'config.toml').read_text())


def inputs():
    result=inherited_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',HERE/'controller.py']:
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def configured(updates):
    cfg=tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    return dict(cfg,updates=updates,checkpoint_interval=8,target_kl=rules()['target_kl'])


def mode(method):
    if method in ['H0','H1','H2']:
        return dict(maximum={'H0':0.,'H1':.1,'H2':.3}[method],margin=False,reject=False,feedback=False,width=False)
    if method in ['H3','H4','H5']:
        return dict(maximum=1.,margin=True,reject=True,feedback=method!='H3',width=method=='H5')
    raise ValueError(method)


def select_budget(ledger,budget):
    eligible=[r for r in ledger if r['total_steps']<=budget]
    if not eligible:raise ValueError('Budget smaller than initial monitoring cost')
    return max(eligible,key=lambda r:r['update'])


def train(method,seed,out,updates=128,parent=None,qualification=None,trial=False,force_reject=False):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback is forbidden')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    settings=rules();spec=mode(method);is_suffix=method.startswith('H');cfg=configured(4 if trial else updates)
    if trial:cfg.update(rollout_steps=64)
    interval=2 if trial else settings['selection_interval'];monitor_interval=4 if trial else settings['monitor_interval']
    selection_n=2 if trial else settings['selection_episodes'];monitor_n=2 if trial else settings['monitor_episodes']
    if is_suffix:
        q=json.loads(Path(qualification).read_text());assert q['eligible'] and q['seed']==seed
        parent=ROOT/q['checkpoint'];assert sha(parent)==q['checkpoint_sha256']
        prefix=q['source_updates'];floor=q['dense_floor'];retained=q['evaluation']
    else:
        q=None;floor=None;retained=None
        prefix=torch.load(parent,map_location='cpu',weights_only=True)['cumulative_updates'] if parent else 0
    offset=200 if is_suffix else (1000+prefix if parent else 0)
    p=base.Policy(30,8).cuda();optimizer=torch.optim.Adam(p.parameters(),lr=cfg['learning_rate'],eps=1e-5)
    controls=[1.,spec['maximum'],0.,False];collector=stream(p,cfg,seed+offset,controls)
    if parent:load(p,optimizer,torch.load(parent,map_location='cpu',weights_only=True))
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    diagnostics=[];monitors=[];decisions=[];resets=[];ledger=[];selection_steps=monitor_steps=0
    anchor=snapshot(p,optimizer)
    feedback=Feedback(shrink=settings['confidence_shrink'],recover=settings['confidence_recover'],minimum=settings['confidence_min'])
    def save(step):
        file=out/f'step{step}.pt'
        torch.save(dict(**snapshot(p,optimizer),config=cfg,method=method,seed=seed,updates=step,
                        cumulative_updates=prefix+step,executed_steps=collector.steps,controls=list(controls),feedback=dict(confidence=feedback.confidence,width=feedback.width),resume_supported=False),file)
        ledger.append(dict(update=step,checkpoint=str(file.relative_to(ROOT)),checkpoint_sha256=sha(file),
                           training_steps=collector.steps,monitor_steps=monitor_steps,selection_steps=selection_steps,
                           total_steps=collector.steps+monitor_steps+selection_steps))
    def monitor(step):
        nonlocal monitor_steps
        evaluation_seed=119000000+seed*10000+(prefix+step)*100
        ev=base.evaluate(p,cfg,evaluation_seed,monitor_n,1.);monitor_steps+=ev['executed_steps']
        monitors.append(dict(update=step,evaluation_seed=evaluation_seed,**ev))
    startup=dict(actual_device=str(next(p.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),environments=len(collector.envs),
                 source=str(Path(parent).relative_to(ROOT)) if parent else None,source_sha256=sha(parent) if parent else None,
                 prefix_updates=prefix,initial_controls=list(controls),normalizer_reinitialized=not bool(parent),
                 optimizer_state_count=len(optimizer.state),environment_reset_seed=seed+offset,exact_physics_resume=False,
                 spec=spec,force_reject_test_only=force_reject)
    (out/'startup.json').write_text(json.dumps(startup,indent=2))
    # Save the inherited learner before any new observations; the private monitor does not change RNG or policy.
    monitor(0);save(0)
    try:
        for step in range(1,cfg['updates']+1):
            if spec['margin'] and (step-1)%interval==0:
                controls[1]=margin_weight(retained['goal_fraction'],q['evaluation']['goal_fraction'],floor,spec['maximum'])*feedback.confidence
            used=list(controls);data,info=collector.collect('composite');t=time.perf_counter()
            with torch.no_grad():
                previous=p.distribution(data['obs'].flatten(0,1))
                reference=torch.distributions.Normal(previous.loc.clone(),previous.scale.clone())
            stats=kl_stopped_update(p,optimizer,data,cfg,feedback.width) if spec['width'] else base.update(p,optimizer,data,cfg)
            p.observe(data['raw_obs'])
            with torch.no_grad():
                updated=p.distribution(p.normalize(data['raw_obs'].flatten(0,1)))
                stats['raw_policy_kl_after_normalizer']=float(torch.distributions.kl_divergence(reference,updated).sum(-1).mean())
            diagnostics.append(dict(update=step,total_steps=collector.steps,controls=used,update_seconds=time.perf_counter()-t,**info,**stats))
            if spec['margin'] and step%interval==0:
                evaluation_seed=118000000+seed*100000+step*100
                ev=base.evaluate(p,cfg,evaluation_seed,selection_n,1.);selection_steps+=ev['executed_steps']
                meets=feasible(ev,floor,settings);accepted=(not spec['reject']) or (meets and not force_reject)
                decisions.append(dict(update=step,evaluation_seed=evaluation_seed,candidate=ev,feasible=meets,accepted=accepted,
                                      efficiency_weight=controls[1],dense_floor=floor,confidence_before=feedback.confidence,width_before=feedback.width))
                if spec['feedback']:feedback.observe(accepted,adapt_width=spec['width'])
                decisions[-1].update(confidence_after=feedback.confidence,width_after=feedback.width)
                if accepted:
                    retained=ev
                    if spec['reject']:anchor=snapshot(p,optimizer)
                else:
                    steps,episodes,serial=collector.steps,collector.episodes,collector.serial
                    dropped=sum(a['steps']>0 for a in collector.acc);collector.close()
                    collector=stream(p,cfg,seed+offset+1000*step,controls);load(p,optimizer,anchor)
                    collector.steps=steps;collector.episodes=episodes;collector.serial=serial
                    resets.append(dict(update=step,reset_seed=seed+offset+1000*step,discarded_partial_episodes=dropped))
            if step%monitor_interval==0 or step==cfg['updates']:monitor(step)
            if step%interval==0 or step==cfg['updates']:save(step)
            (out/'progress.json').write_text(json.dumps(dict(update=step,updates=cfg['updates'],executed_steps=collector.steps,
                                                           physical_steps=collector.steps+monitor_steps+selection_steps,
                                                           seconds=time.perf_counter()-started,last_update=diagnostics[-1])))
    finally:collector.close()
    budget=select_budget(ledger,settings['experience_budget']) if is_suffix else None
    result=dict(config=cfg,method=method,seed=seed,actual_device='cuda:0',executed_steps=collector.steps,source_updates=prefix,
                monitor_steps=monitor_steps,selection_steps=selection_steps,total_suffix_steps=collector.steps+monitor_steps+selection_steps,
                diagnostics=diagnostics,monitors=monitors,decisions=decisions,resets=resets,ledger=ledger,budget_endpoint=budget,
                qualification=q,training_episodes=collector.episodes,seconds=time.perf_counter()-started,trial=trial,
                force_reject_test_only=force_reject)
    (out/'result.json').write_text(json.dumps(result,indent=2));(out/'inputs.json').write_text(json.dumps(inputs(),indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method');p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=128);p.add_argument('--parent',type=Path);p.add_argument('--qualification',type=Path)
    p.add_argument('--trial',action='store_true');p.add_argument('--force-reject',action='store_true');a=p.parse_args()
    r=train(a.method,a.seed,a.output,a.updates,a.parent,a.qualification,a.trial,a.force_reject)
    print(json.dumps(dict(method=r.get('method'),seed=a.seed,eligible=r.get('eligible'),seconds=r.get('seconds'))))
