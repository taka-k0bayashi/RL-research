"""Finite-horizon Box2D PPO baseline; CUDA inference with batched CPU physics."""
from __future__ import annotations
import json,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from rl_lab.envs import make_environment


class Policy(nn.Module):
    def __init__(self,observations,actions):
        super().__init__()
        def network(inputs,outputs):
            net=nn.Sequential(nn.Linear(inputs,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,outputs))
            for layer in net:
                if isinstance(layer,nn.Linear):nn.init.orthogonal_(layer.weight,np.sqrt(2));nn.init.zeros_(layer.bias)
            return net
        self.actor=network(observations,actions);self.critic=network(observations+1,1)
        nn.init.orthogonal_(self.actor[-1].weight,.01);nn.init.orthogonal_(self.critic[-1].weight,1.)
        self.log_std=nn.Parameter(torch.full((actions,),-.5))
        self.register_buffer('obs_mean',torch.zeros(observations));self.register_buffer('obs_var',torch.ones(observations));self.register_buffer('obs_count',torch.tensor(1e-4))

    @torch.no_grad()
    def observe(self,obs):
        batch=obs.reshape(-1,obs.shape[-1]);mean=batch.mean(0);var=batch.var(0,correction=0);n=len(batch)
        delta=mean-self.obs_mean;total=self.obs_count+n
        merged=(self.obs_var*self.obs_count+var*n+delta.square()*self.obs_count*n/total)/total
        self.obs_mean.add_(delta*n/total);self.obs_var.copy_(merged);self.obs_count.copy_(total)

    def normalize(self,obs):return ((obs-self.obs_mean)/self.obs_var.clamp_min(1e-4).sqrt()).clamp(-10,10)
    def distribution(self,normalized):return Normal(self.actor(normalized),self.log_std.clamp(-3,1).exp())
    def value(self,normalized,remaining):return self.critic(torch.cat([normalized,remaining[...,None]],-1)).squeeze(-1)


def gae(rewards,values,next_values,dones,gamma,lam):
    """Both physical failure and finite-horizon end have zero terminal value."""
    result=torch.zeros_like(rewards);running=torch.zeros_like(rewards[0])
    for t in range(len(rewards)-1,-1,-1):
        active=(~dones[t]).float()
        delta=rewards[t]+gamma*next_values[t]*active-values[t]
        running=delta+gamma*lam*active*running;result[t]=running
    return result,result+values


def update(policy,optimizer,data,cfg):
    obs=data['obs'].flatten(0,1);remaining=data['remaining'].flatten();actions=data['actions'].flatten(0,1)
    logp=data['logp'].flatten();advantages=data['advantages'].flatten();targets=data['targets'].flatten()
    advantages=(advantages-advantages.mean())/advantages.std(correction=0).clamp_min(1e-8)
    before=torch.cat([p.detach().flatten() for p in policy.actor.parameters()]+[policy.log_std.detach().flatten()]).clone()
    kls=[];clips=[]
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(obs),device=obs.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);new=dist.log_prob(actions[ids]).sum(-1);ratio=(new-logp[ids]).exp()
            surrogate=torch.minimum(ratio*advantages[ids],ratio.clamp(1-cfg['ppo_clip'],1+cfg['ppo_clip'])*advantages[ids])
            loss=-surrogate.mean()-cfg['entropy']*dist.entropy().sum(-1).mean()+.5*(policy.value(obs[ids],remaining[ids])-targets[ids]).square().mean()
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([*policy.actor.parameters(),policy.log_std],.5)
            torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),.5);optimizer.step()
            kls.append(float(((ratio-1)-(new-logp[ids])).mean().detach()));clips.append(float((abs(ratio-1)>cfg['ppo_clip']).float().mean().detach()))
    after=torch.cat([p.detach().flatten() for p in policy.actor.parameters()]+[policy.log_std.detach().flatten()])
    return dict(actor_delta_norm=float((after-before).norm()),approximate_kl=float(np.mean(kls)),clip_fraction=float(np.mean(clips)))


def options(cfg):
    return dict(command_range=[cfg['command'],cfg['command']],episode_seconds=cfg['episode_seconds'],initial_joint_noise=.05)


class Collector:
    def __init__(self,policy,cfg,seed):
        self.policy=policy;self.cfg=cfg;self.seed=seed;self.steps=0;self.episodes=[];self.serial=0
        self.envs=[make_environment('a2_2d',options(cfg)) for _ in range(cfg['environments'])]
        self.obs=np.stack([e.reset(seed*100000+i) for i,e in enumerate(self.envs)])
        self.remaining=np.ones(len(self.envs),dtype=np.float32)
        self.acc=[dict(steps=0,goal=0.,weighted=0.,squared_error=0.,distance=0.,danger_steps=0) for _ in self.envs]
        policy.observe(torch.as_tensor(self.obs,device='cuda'))

    def collect(self,method):
        cfg=self.cfg;p=self.policy;stored={name:[] for name in ['obs','remaining','actions','logp','values','next_values','dones','rewards','raw_obs']}
        start=time.perf_counter();completed_before=len(self.episodes)
        for _ in range(cfg['rollout_steps']):
            raw=torch.as_tensor(self.obs,device='cuda');remaining=torch.as_tensor(self.remaining,device='cuda')
            with torch.no_grad():
                obs=p.normalize(raw);dist=p.distribution(obs);actions=dist.sample();logp=dist.log_prob(actions).sum(-1);values=p.value(obs,remaining)
            act=actions.cpu().numpy();next_obs=[];remaining_next=[];rewards=[];dones=[]
            for i,(env,action) in enumerate(zip(self.envs,act)):
                new,weighted,terminated,truncated,info=env.step_detailed(action);done=terminated or truncated
                goal=info['raw_reward_terms']['tracking_lin_vel']*env.control_dt
                rewards.append(weighted if method=='composite' else goal);dones.append(done);next_obs.append(new);remaining_next.append(info['remaining_time'])
                a=self.acc[i];a['steps']+=1;a['goal']+=goal;a['weighted']+=weighted
                a['squared_error']+=(info['forward_velocity']-cfg['command'])**2;a['distance']=info['position']
                a['danger_steps']+=int(abs(env._base.angle)>.5)
                if done:
                    self.episodes.append(dict(**a,terminated=terminated,truncated=truncated,goal_fraction=a['goal']/cfg['episode_seconds'],
                                              normalized_rmse=float(np.sqrt(a['squared_error']/a['steps'])/cfg['command']),
                                              success=bool(not terminated and a['distance']>=.5*cfg['command']*cfg['episode_seconds'] and np.sqrt(a['squared_error']/a['steps'])<=.5*cfg['command'])))
            with torch.no_grad():next_values=p.value(p.normalize(torch.as_tensor(np.stack(next_obs),device='cuda')),torch.tensor(remaining_next,device='cuda',dtype=torch.float32))
            for name,value in dict(obs=obs,remaining=remaining,actions=actions,logp=logp,values=values,next_values=next_values,
                                   rewards=torch.tensor(rewards,device='cuda'),dones=torch.tensor(dones,device='cuda'),raw_obs=raw).items():stored[name].append(value.detach())
            for i,done in enumerate(dones):
                if done:
                    self.serial+=1;next_obs[i]=self.envs[i].reset(self.seed*100000+10000+self.serial);remaining_next[i]=1.
                    self.acc[i]=dict(steps=0,goal=0.,weighted=0.,squared_error=0.,distance=0.,danger_steps=0)
            self.obs=np.stack(next_obs);self.remaining=np.asarray(remaining_next,dtype=np.float32);self.steps+=len(self.envs)
        data={name:torch.stack(value) for name,value in stored.items()}
        data['advantages'],data['targets']=gae(data['rewards'],data['values'],data['next_values'],data['dones'],cfg['gamma'],cfg['gae_lambda'])
        return data,dict(rollout_seconds=time.perf_counter()-start,new_episodes=len(self.episodes)-completed_before,executed_steps=cfg['environments']*cfg['rollout_steps'])

    def close(self):
        for e in self.envs:e.close()


@torch.no_grad()
def evaluate(policy,cfg,seed,episodes,noise):
    # A private generator prevents audit calls changing training exploration.
    generator=torch.Generator(device='cuda').manual_seed(seed);results=[];steps=0
    envs=[make_environment('a2_2d',options(cfg)) for _ in range(min(cfg['environments'],episodes))]
    try:
        for start in range(0,episodes,len(envs)):
            batch=envs[:min(len(envs),episodes-start)];obs=np.stack([e.reset(seed+start+i) for i,e in enumerate(batch)]);remaining=np.ones(len(batch),dtype=np.float32)
            active=np.ones(len(batch),dtype=bool);acc=[dict(goal=0.,distance=0.,squared_error=0.,steps=0,terminated=False) for _ in batch]
            while active.any():
                ids=np.flatnonzero(active);norm=policy.normalize(torch.as_tensor(obs[ids],device='cuda'));dist=policy.distribution(norm)
                actions=dist.loc+noise*dist.scale*torch.randn(dist.loc.shape,generator=generator,device='cuda')
                for i,action in zip(ids,actions.cpu().numpy()):
                    new,_,terminated,truncated,info=batch[i].step_detailed(action);steps+=1;obs[i]=new;remaining[i]=info['remaining_time'];a=acc[i]
                    a['goal']+=info['raw_reward_terms']['tracking_lin_vel']*batch[i].control_dt;a['squared_error']+=(info['forward_velocity']-cfg['command'])**2
                    a['distance']=info['position'];a['steps']+=1;a['terminated']=terminated
                    if terminated or truncated:active[i]=False
            for a in acc:
                rmse=float(np.sqrt(a['squared_error']/a['steps'])/cfg['command'])
                results.append(dict(**a,normalized_rmse=rmse,success=not a['terminated'] and rmse<=.5 and a['distance']>=.5*cfg['command']*cfg['episode_seconds']))
    finally:
        for e in envs:e.close()
    return dict(episodes=episodes,executed_steps=steps,success=float(np.mean([a['success'] for a in results])),fall_rate=float(np.mean([a['terminated'] for a in results])),
                mean_distance=float(np.mean([a['distance'] for a in results])),normalized_rmse=float(np.mean([a['normalized_rmse'] for a in results])),goal_fraction=float(np.mean([a['goal']/cfg['episode_seconds'] for a in results])))


def run(cfg,method,seed,out):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    env=make_environment('a2_2d',options(cfg));policy=Policy(env.observation_shape[0],env.action_size).cuda();env.close()
    optimizer=torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'],eps=1e-5);collector=Collector(policy,cfg,seed)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();diagnostics=[];audits=[]
    def save(step):
        torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                        config=cfg,method=method,seed=seed,updates=step,executed_steps=collector.steps,resume_supported=False,
                        resume_limitation='Box2D contact solver state is not serialized; these are evaluation checkpoints, not exact training resumes.'),out/f'step{step}.pt')
    def audit(step,n):
        for noise in [0.,1.]:audits.append(dict(update=step,noise=noise,**evaluate(policy,cfg,30000000+seed,n,noise)))
    startup=dict(actual_device=str(next(policy.parameters()).device),allocated_bytes=torch.cuda.memory_allocated(),device_name=torch.cuda.get_device_name(0),
                 environments=len(collector.envs),physics_execution='sequential CPU Box2D, batched CUDA policy inference',method=method,seed=seed)
    (out/'startup.json').write_text(json.dumps(startup,indent=2));save(0);audit(0,cfg['evaluation_episodes'])
    try:
        for step in range(1,cfg['updates']+1):
            data,info=collector.collect(method);update_start=time.perf_counter();stats=update(policy,optimizer,data,cfg)
            policy.observe(data['raw_obs']);diagnostics.append(dict(update=step,total_steps=collector.steps,update_seconds=time.perf_counter()-update_start,**info,**stats))
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:
                save(step);audit(step,cfg['final_evaluation_episodes'] if step==cfg['updates'] else cfg['evaluation_episodes'])
            (out/'progress.json').write_text(json.dumps(dict(update=step,updates=cfg['updates'],executed_steps=collector.steps,seconds=time.perf_counter()-started,last_update=diagnostics[-1])))
    finally:collector.close()
    record=dict(config=cfg,method=method,seed=seed,seconds=time.perf_counter()-started,actual_device='cuda:0',executed_steps=collector.steps,
                audit_steps=sum(a['executed_steps'] for a in audits),diagnostics=diagnostics,evaluations=audits,training_episodes=collector.episodes)
    (out/'result.json').write_text(json.dumps(record,indent=2));return record
