"""Rollback-independent rejection feedback; local KL stopping is not a guarantee."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class Feedback:
    confidence: float = 1.
    width: float = 1.
    shrink: float = .5
    recover: float = 1.1
    minimum: float = 1e-3

    def observe(self, accepted, adapt_width=False):
        factor = self.recover if accepted else self.shrink
        self.confidence = float(np.clip(self.confidence * factor, self.minimum, 1.))
        if adapt_width:
            self.width = float(np.clip(self.width * factor, self.minimum, 1.))


def kl_stopped_update(policy, optimizer, data, cfg, width):
    """Stop after a minibatch exceeds mean Gaussian KL; overshoot is recorded.

    This limits PPO work on the collected states. It is not a hard KL bound,
    does not cover unseen states, and does not constrain the later RMS update.
    """
    obs=data['obs'].flatten(0,1);remaining=data['remaining'].flatten()
    actions=data['actions'].flatten(0,1);oldlog=data['logp'].flatten()
    adv=data['advantages'].flatten();targets=data['targets'].flatten()
    adv=(adv-adv.mean())/adv.std(correction=0).clamp_min(1e-8)
    with torch.no_grad():
        old=policy.distribution(obs)
        reference=torch.distributions.Normal(old.loc.clone(),old.scale.clone())
    before=torch.cat([p.detach().flatten() for p in policy.actor.parameters()]+[policy.log_std.detach().flatten()]).clone()
    target=cfg['target_kl']*width
    # Adam's scalar metadata must remain loadable with torch.load(weights_only=True).
    for group in optimizer.param_groups:group['lr']=float(cfg['learning_rate']*np.sqrt(width))
    stopped=False;kls=[];clips=[];measured=0.;minibatches=0
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(obs),device=obs.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);logp=dist.log_prob(actions[ids]).sum(-1)
            ratio=(logp-oldlog[ids]).exp()
            loss=-torch.minimum(ratio*adv[ids],ratio.clamp(1-cfg['ppo_clip'],1+cfg['ppo_clip'])*adv[ids]).mean()
            loss-=cfg['entropy']*dist.entropy().sum(-1).mean()
            loss+=.5*(policy.value(obs[ids],remaining[ids])-targets[ids]).square().mean()
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([*policy.actor.parameters(),policy.log_std],.5)
            torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),.5);optimizer.step();minibatches+=1
            with torch.no_grad():
                measured=float(torch.distributions.kl_divergence(reference,policy.distribution(obs)).sum(-1).mean())
                kls.append(float(((ratio-1)-(logp-oldlog[ids])).mean()))
                clips.append(float((abs(ratio-1)>cfg['ppo_clip']).float().mean()))
            if measured>target:stopped=True;break
        if stopped:break
    after=torch.cat([p.detach().flatten() for p in policy.actor.parameters()]+[policy.log_std.detach().flatten()])
    return dict(actor_delta_norm=float((after-before).norm()),approximate_kl=float(np.mean(kls)),
                clip_fraction=float(np.mean(clips)),measured_kl=measured,kl_target=target,
                kl_stopped=stopped,minibatches=minibatches,learning_rate=optimizer.param_groups[0]['lr'])
