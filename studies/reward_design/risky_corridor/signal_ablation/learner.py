"""Controlled critic/credit-assignment/clipping ablation; gradients use ascent signs."""
import copy
import torch
from rl_lab.algorithms.risky_corridor_ppo import loo
from studies.reward_design.risky_corridor.learning_diagnostics.learner import DiagnosticPolicy


class Policy(DiagnosticPolicy):
    def __init__(self):
        super().__init__(True)
        # Independent parameters, identical initial composite value and actor RNG.
        self.failure_critic = copy.deepcopy(self.critic)
        self.combined_critic = copy.deepcopy(self.critic)
        with torch.no_grad():
            self.failure_critic[-1].weight.zero_()
            self.failure_critic[-1].bias.zero_()

    def values(self, obs, remaining):
        x = torch.cat([obs, torch.full_like(obs[..., :1], remaining)], -1)
        return [m(x).squeeze(-1) for m in [self.critic, self.failure_critic, self.combined_critic]]


def actor_parameters(policy):
    return [policy.log_std, *policy.actor.parameters()]


def critic_parameters(policy, method):
    nets = [policy.combined_critic] if method == 'B0' else [policy.critic]
    if method in ['B1', 'B2']:
        nets.append(policy.failure_critic)
    return [p for net in nets for p in net.parameters()]


@torch.no_grad()
def collect(policy, env):
    obs = env.reset()
    keys = ['obs', 'latent', 'logp', 'remaining', 'active', 'reward', 'vg', 'vf', 'vc', 'speed_before']
    data = {k: [] for k in keys}
    for t in range(env.horizon):
        dist = policy.distribution(obs)
        latent = dist.sample()
        remaining = (env.horizon-t)/env.horizon
        vg, vf, vc = policy.values(obs, remaining)
        speed = env.v.clone()
        new, reward, info = env.step(latent.tanh())
        values = [obs, latent, dist.log_prob(latent).sum(-1), torch.full_like(vg, remaining),
                  info['active'], reward, vg, vf, vc, speed]
        for k, v in zip(keys, values):
            data[k].append(v)
        obs = new
    return {k: torch.stack(v) for k, v in data.items()}


def gae(reward, value, active, lam):
    carry = torch.zeros_like(value[0])
    future = torch.zeros_like(carry)
    advantage, returns = torch.zeros_like(value), torch.zeros_like(value)
    for t in range(len(value)-1, -1, -1):
        nxt = value[t+1]*active[t+1] if t+1 < len(value) else 0.
        carry = (reward[t]+nxt-value[t]+lam*carry)*active[t]
        future = (reward[t]+future)*active[t]
        advantage[t], returns[t] = carry, future
    return advantage, advantage+value, returns


def signals(data, method, config):
    g, f = data['reward'][:, :, 0], data['reward'][:, :, 2]
    ag, tg, rg = gae(g, data['vg'], data['active'], config['gae_lambda'])
    af, tf, rf = gae(f, data['vf'], data['active'], config['gae_lambda'])
    ac, tc, rc = gae(g-config['failure_penalty']*f, data['vc'], data['active'], config['gae_lambda'])
    if method in ['B3', 'B4']:
        failure = f.sum(0)
        baseline, _ = loo(failure)
        af = (failure-baseline).expand_as(ag)*data['active']
    if method != 'B0':
        ac = ag-config['failure_penalty']*af
    scale = ac[data['active']].std().clamp_min(.01)
    return dict(ag=ag, af=af, ac=ac, tg=tg, tf=tf, tc=tc, rg=rg, rf=rf, rc=rc, scale=scale)


def surrogate(ratio, advantage, clip=.2):
    return torch.minimum(ratio*advantage, ratio.clamp(1-clip, 1+clip)*advantage)


def loss_parts(ratio, ag, af, ac, method, penalty, clip):
    if method in ['B2', 'B4']:
        lg = surrogate(ratio, ag, clip)
        le = surrogate(ratio, -af, clip)
        residual = torch.zeros_like(lg)
    else:
        clipped = ratio.clamp(1-clip, 1+clip)
        branch = torch.where(ratio*ac <= clipped*ac, ratio, clipped)
        lg, le = branch*ag, branch*(-af)
        residual = branch*(ac-(ag-penalty*af))
    return lg, le, residual


def flatten(values):
    return torch.cat([v.detach().flatten() for v in values])


def gradient_parts(policy, data, sig, method, config):
    mask = data['active']
    dist = policy.distribution(data['obs'][mask])
    logp = dist.log_prob(data['latent'][mask]).sum(-1)
    ratio = (logp-data['logp'][mask]).exp()
    parts = loss_parts(ratio, sig['ag'][mask], sig['af'][mask], sig['ac'][mask], method,
                       config['failure_penalty'], config['ppo_clip'])
    params = actor_parameters(policy)
    grads = []
    for index, val in enumerate([*parts, surrogate(ratio, sig['rg'][mask], config['ppo_clip'])]):
        if val.requires_grad:
            scale = 1. if index == 3 else sig['scale']
            gs = torch.autograd.grad(val.mean()/scale, params, retain_graph=True)
            grads.append(flatten(gs))
        else:
            grads.append(torch.zeros(sum(p.numel() for p in params), device=ratio.device))
    gg, ge, residual, mc = grads
    gn, en = gg.norm(), ge.norm()
    combined = gg+config['failure_penalty']*ge+residual
    return grads, dict(goal_grad_norm=float(gn), weighted_failure_grad_norm=float(config['failure_penalty']*en),
        gradient_cosine=float(torch.dot(gg, ge)/(gn*en).clamp_min(1e-20)),
        gradient_cosine_defined=int(gn>1e-12 and en>1e-12),
        value_residual_grad_norm=float(residual.norm()), total_surrogate_grad_norm=float(combined.norm()),
        mc_goal_grad_norm=float(mc.norm()), clip_fraction=float(((ratio-1).abs()>config['ppo_clip']).float().mean()))


def diagnostics(policy, data, sig, method, penalty):
    mask = data['active']
    f = data['reward'][:, :, 2].sum(0)
    summary = dict(failures=int(f.sum()), zero_failure_rollout=int(f.sum()==0),
        failure_advantage_mean_abs=float(sig['af'][mask].abs().mean()),
        failure_advantage_std=float(sig['af'][mask].std()),
        combined_advantage_std=float(sig['ac'][mask].std()), normalization_scale=float(sig['scale']),
        goal_critic_trained=int(method!='B0'), failure_critic_trained=int(method in ['B1','B2']),
        combined_critic_trained=int(method=='B0'),
        goal_component_reference_only=int(method=='B0'), failure_advantage_identified=int(method!='B0'),
        baseline_residual_advantage_mean_abs=float((sig['ac']-(sig['ag']-penalty*sig['af']))[mask].abs().mean()))
    for name, pred, ret in [('goal',data['vg'],sig['rg']),('failure',data['vf'],sig['rf']),('combined',data['vc'],sig['rc'])]:
        error = pred[mask]-ret[mask]
        variance = ret[mask].var(unbiased=False)
        summary.update({name+'_value_bias':float(error.mean()), name+'_value_rmse':float(error.square().mean().sqrt()),
                        name+'_explained_variance':float(1-error.var(unbiased=False)/variance.clamp_min(1e-12)),
                        name+'_return_variance':float(variance)})
    with torch.no_grad():
        mean = policy.actor(data['obs'][mask]).tanh()
        summary.update(acceleration_mean=float(mean[:,0].mean()), turn_mean=float(mean[:,1].mean()),
                       acceleration_log_std=float(policy.log_std[0]), turn_log_std=float(policy.log_std[1]))
    return summary


def update(policy, actor_optimizer, critic_optimizer, data, method, config, measure_after=False, capture=False):
    sig = signals(data, method, config)
    grads, summary = gradient_parts(policy, data, sig, method, config)
    summary.update(diagnostics(policy, data, sig, method, config['failure_penalty']))
    actor = actor_parameters(policy)
    before = flatten(actor).clone()
    mask = data['active']
    obs, latent, old = data['obs'][mask], data['latent'][mask], data['logp'][mask]
    critic_obs = torch.cat([obs, data['remaining'][mask][:, None]], -1)
    ag, af, ac = sig['ag'][mask], sig['af'][mask], sig['ac'][mask]
    targets = {k: sig[k][mask] for k in ['tg','tf','tc']}
    critic_params = critic_parameters(policy, method)
    stats = []
    for _ in range(config['epochs']):
        for ids in torch.randperm(len(ac), device=obs.device).split(config['minibatch_size']):
            dist = policy.distribution(obs[ids])
            logp = dist.log_prob(latent[ids]).sum(-1)
            ratio = (logp-old[ids]).exp()
            if method in ['B2', 'B4']:
                objective = (surrogate(ratio, ag[ids], config['ppo_clip'])
                    +config['failure_penalty']*surrogate(ratio, -af[ids], config['ppo_clip'])).mean()/sig['scale']
            else:
                objective = surrogate(ratio, ac[ids], config['ppo_clip']).mean()/sig['scale']
            if method == 'B0':
                critic_loss = .5*(policy.combined_critic(critic_obs[ids]).squeeze(-1)-targets['tc'][ids]).square().mean()
            else:
                critic_loss = .5*(policy.critic(critic_obs[ids]).squeeze(-1)-targets['tg'][ids]).square().mean()
                if method in ['B1','B2']:
                    critic_loss = critic_loss+.5*(policy.failure_critic(critic_obs[ids]).squeeze(-1)-targets['tf'][ids]).square().mean()
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            (-objective-config['entropy']*dist.entropy().sum(-1).mean()+critic_loss).backward()
            actor_norm = torch.nn.utils.clip_grad_norm_(actor, config['actor_clip'])
            critic_norm = torch.nn.utils.clip_grad_norm_(critic_params, config['critic_clip'])
            actor_optimizer.step()
            critic_optimizer.step()
            with torch.no_grad():
                stats.append(torch.stack([actor_norm,critic_norm,((ratio-1)-(logp-old[ids])).mean(),
                                          ((ratio-1).abs()>config['ppo_clip']).float().mean()]))
    delta = flatten(actor)-before
    gg, ge, residual, mc = grads
    summary.update(actor_delta_norm=float(delta.norm()), goal_dot_delta=float(torch.dot(gg,delta)),
        weighted_failure_dot_delta=float(config['failure_penalty']*torch.dot(ge,delta)),
        value_residual_dot_delta=float(torch.dot(residual,delta)), mc_goal_dot_delta=float(torch.dot(mc,delta)),
        total_surrogate_dot_delta=float(torch.dot(gg+config['failure_penalty']*ge+residual,delta)))
    summary.update(zip(['actor_grad_norm','critic_grad_norm','policy_kl','update_clip_fraction'],
                       torch.stack(stats).mean(0).cpu().tolist()))
    if measure_after:
        _, after = gradient_parts(policy, data, sig, method, config)
        summary.update({'after_'+k:v for k,v in after.items()})
    return (summary, delta, grads) if capture else (summary, delta)
