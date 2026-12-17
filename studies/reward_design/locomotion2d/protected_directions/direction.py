"""Complete-episode MC gradients and a low-rank Fisher trust-region proposal.

No PPO/GAE or critic is used by this arm. RMS statistics are frozen. The local
constraints are estimates, not finite-update performance guarantees.
"""
import itertools
import numpy as np
import torch
from torch.distributions import Normal, kl_divergence
from studies.reward_design.risky_corridor.constrained_updates.optimization import conjugate_gradient
from .settings import FISHER_DAMPING, TRUST_KL, WORK_COEFFICIENT


def actor_parameters(p):
    return [*p.actor.parameters(), p.log_std]


def flatten(values):
    return torch.cat([v.reshape(-1) for v in values])


@torch.no_grad()
def assign(params, vector):
    offset = 0
    for p in params:
        p.copy_(vector[offset:offset+p.numel()].view_as(p)); offset += p.numel()
    assert offset == len(vector)


def ball_halfspaces(c, a, b, radius):
    """Exact active-set enumeration in <=7 dimensions, double precision."""
    c, a, b = [np.asarray(x, dtype=float) for x in (c, a, b)]
    best = None
    for size in range(min(len(b), len(c))+1):
        for subset in itertools.combinations(range(len(b)), size):
            if subset:
                rows = a[list(subset)]; target = b[list(subset)]
                inverse = np.linalg.pinv(rows @ rows.T, rcond=1e-10)
                v0 = rows.T @ inverse @ target
                if np.max(np.abs(rows @ v0-target)) > 1e-7: continue
                projected = c-rows.T @ inverse @ (rows @ c)
            else:
                v0 = np.zeros_like(c); projected = c.copy()
            remaining = radius**2-v0 @ v0
            if remaining < -1e-9: continue
            norm = np.linalg.norm(projected)
            v = v0 if norm < 1e-12 else v0-np.sqrt(max(0., remaining))*projected/norm
            if np.any(a @ v < b-1e-7): continue
            if best is None or c @ v < c @ best: best = v
    return best


def episode_gradient(p, traces, returns):
    params = actor_parameters(p)
    y = torch.tensor(returns, dtype=torch.float64, device='cuda')
    advantage = y-(y.sum()-y)/(len(y)-1)
    scores = []
    for trace in traces:
        obs = torch.as_tensor(trace['raw_obs'], dtype=torch.float32, device='cuda')
        action = torch.as_tensor(trace['action'], dtype=torch.float32, device='cuda')
        dist = p.distribution(p.normalize(obs))
        scores.append(dist.log_prob(action).double().sum())
    objective = (torch.stack(scores)*advantage).mean()
    gradient = flatten(torch.autograd.grad(objective, params)).detach()
    return gradient


def score_objective(p, traces, returns):
    y = np.asarray(returns, dtype=float); advantages = y-(y.sum()-y)/(len(y)-1)
    value = 0.
    with torch.no_grad():
        for trace, adv in zip(traces, advantages):
            obs = torch.tensor(trace['raw_obs'], device='cuda', dtype=torch.float32)
            action = torch.tensor(trace['action'], device='cuda', dtype=torch.float32)
            value += p.distribution(p.normalize(obs)).log_prob(action).double().sum().item()*adv/len(y)
    return value


def fisher(p, raw):
    params = actor_parameters(p)
    dist = p.distribution(p.normalize(raw)); old = Normal(dist.loc.detach(), dist.scale.detach())
    kl = kl_divergence(old, dist).sum(-1).mean()
    first = flatten(torch.autograd.grad(kl, params, create_graph=True))
    def multiply(v):
        result = flatten(torch.autograd.grad(first @ v, params, retain_graph=True))
        return result.detach()+FISHER_DAMPING*v
    return multiply, old


def propose(p, samples, references, width=1., numerical_check=False):
    params = actor_parameters(p); anchor = flatten(params).detach().clone()
    constraints = []; bounds = []; labels = []; raw = []; gradients = {}
    for case, (result, traces) in samples.items():
        rows = result['rows']; ref = references[case]
        goal = [r['goal_fraction'] for r in rows]; fall = [float(r['fall']) for r in rows]
        gg = episode_gradient(p, traces, goal); gf = episode_gradient(p, traces, fall)
        gradients[case] = gg
        constraints.extend([gg, -gf])
        bounds.extend([ref['goal_fraction']-.05-result['goal_fraction'], result['fall']-(ref['fall']+.10)])
        labels.extend([case+'_goal', case+'_nonfall'])
        raw.extend([t['raw_obs'] for t in traces])
    flat_result, flat_traces = samples['flat']
    costs = [r['work']*WORK_COEFFICIENT for r in flat_result['rows']]
    gc = episode_gradient(p, flat_traces, costs)
    raw = torch.tensor(np.concatenate(raw), device='cuda', dtype=torch.float32)
    idx = torch.linspace(0, len(raw)-1, min(256, len(raw)), device='cuda').long()
    raw = raw[idx]; multiply, old = fisher(p, raw)
    proof = {}
    if numerical_check:
        v = torch.linspace(-1., 1., len(anchor), device='cuda'); v /= v.norm()
        w = torch.cos(torch.arange(len(anchor), device='cuda', dtype=torch.float32)); w /= w.norm()
        fv, fw = multiply(v), multiply(w)
        symmetry = abs((v @ fw-w @ fv).item())
        assert symmetry < 2e-4 and (v @ fv).item() > 0
        g = gradients['flat']; direction = g/g.norm().clamp_min(1e-12); epsilon = .001
        goal = [r['goal_fraction'] for r in flat_result['rows']]
        assign(params, anchor+epsilon*direction); plus = score_objective(p, flat_traces, goal)
        assign(params, anchor-epsilon*direction); minus = score_objective(p, flat_traces, goal)
        assign(params, anchor)
        fd = (plus-minus)/(2*epsilon); exact = (g @ direction).item()
        relative = abs(fd-exact)/max(abs(exact), 1e-5)
        assert relative < .08, (fd, exact, relative)
        proof = dict(fisher_symmetry_error=symmetry, finite_difference=fd, analytic_derivative=exact,
                     finite_difference_relative_error=relative, fisher_positive=True)
        # Parameter assignment invalidates the old autograd graph.
        multiply, old = fisher(p, raw)
    vectors = [gc, *constraints]; basis = []; cg_residuals = []
    for g in vectors:
        if g.norm().item() < 1e-10: continue
        normalized = g/g.norm()
        solution = conjugate_gradient(multiply, normalized, 64)
        cg_residuals.append(float((multiply(solution)-normalized).norm().item()))
        basis.append(solution)
    bmat = torch.stack(basis, dim=1)
    gram = (bmat.T @ torch.stack([multiply(v) for v in basis], dim=1)).double().cpu().numpy()
    eigen, rotation = np.linalg.eigh((gram+gram.T)/2)
    keep = eigen > max(eigen.max()*1e-8, 1e-12)
    assert keep.any()
    transform = rotation[:, keep]/np.sqrt(eigen[keep])[None, :]
    embedding = bmat @ torch.tensor(transform, device='cuda', dtype=torch.float32)
    c = (gc @ embedding).double().cpu().numpy()
    a = (torch.stack(constraints) @ embedding).double().cpu().numpy(); lower = np.asarray(bounds)
    delta = TRUST_KL*width
    small = ball_halfspaces(c, a, lower, np.sqrt(2*delta))
    info = dict(rank=int(keep.sum()), cg_residuals=cg_residuals, labels=labels, bounds=bounds,
                trust_delta=delta, damping=FISHER_DAMPING, numerical_checks=proof, frozen_rms=True,
                optimizer_used=False, ppo_updates=0)
    if small is None:
        return dict(**info, status='local_problem_infeasible', actor_delta_norm=0., actual_kl=0., linear_residuals=None)
    step = embedding @ torch.tensor(small, device='cuda', dtype=torch.float32)
    accepted_fraction = None
    for fraction in [1., .5, .25, .125, .0625, .03125, .015625, .0078125]:
        if np.any(a @ (small*fraction) < lower-2e-6): continue
        assign(params, anchor+fraction*step)
        with torch.no_grad():
            new = p.distribution(p.normalize(raw)); actual = kl_divergence(old, new).sum(-1).mean().item()
        if np.isfinite(actual) and actual <= delta*1.05:
            accepted_fraction = fraction; break
    if accepted_fraction is None:
        assign(params, anchor)
        return dict(**info, status='line_search_failed', actor_delta_norm=0., actual_kl=0., linear_residuals=None)
    residual = a @ (small*accepted_fraction)-lower
    assert residual.min() >= -2e-6
    return dict(**info, status='proposed', fraction=accepted_fraction, actual_kl=float(actual),
                predicted_cost_change=float(c @ small*accepted_fraction), linear_residuals=residual.tolist(),
                actor_delta_norm=float((flatten(params).detach()-anchor).norm().item()))
