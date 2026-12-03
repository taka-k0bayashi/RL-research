"""Exact independent-factor geometry for nonlinear Risky Progress.

Velocity logit zero is fixed; the remaining four logits are free or restricted
to a*v. Control remains the original base(u)*exp(y*u) family. No damping.
"""
import numpy as np

from rl_lab.algorithms.risky_progress_learning import V, U, Q, BASE, normalize
from rl_lab.algorithms.risky_progress_natural import _log1p_minus_x, _expm1_minus_x


def statistics(theta, powers):
    pv = normalize(theta[:, :5])
    pu = normalize(theta[:, 5:6]*U+np.log(BASE))
    mean = pv@V; mu = pu@U; reference = pu@Q
    vk = V[None, :]**np.asarray(powers)[:, None]
    moment = (pv*vk).sum(-1)
    var = (pv*(V-mean[:, None])**2).sum(-1)
    vu = (pu*(U-mu[:, None])**2).sum(-1)
    cov = (pv*(V-mean[:, None])*(vk-moment[:, None])).sum(-1)
    cq = (pu*(U-mu[:, None])*(Q-reference[:, None])).sum(-1)
    return dict(pv=pv, pu=pu, objective=mean, variance=var, var_u=vu,
                moment=moment, reference=reference, skill=1-reference,
                failure_rate=moment*reference, cov_vk=cov, cov_uq=cq, vk=vk)


def metric(state, left, right):
    p = state['pv']
    lc = left[:, :5]-(p*left[:, :5]).sum(-1)[:, None]
    rc = right[:, :5]-(p*right[:, :5]).sum(-1)[:, None]
    return (p*lc*rc).sum(-1)+state['var_u']*left[:, 5]*right[:, 5]


def natural_components(state, categorical):
    n = len(categorical)
    goal = np.zeros((n, 6)); goal[:, :5] = V
    raw = np.zeros_like(goal)
    raw[:, :5] = -state['reference'][:, None]*state['vk']
    slope = np.divide(state['cov_vk'], state['variance'], out=np.zeros(n), where=state['variance'] > 0)
    raw[~categorical, :5] = (-state['reference']*slope)[~categorical, None]*V
    raw[:, 5] = np.divide(-state['moment']*state['cov_uq'], state['var_u'],
                         out=np.zeros(n), where=state['var_u'] > 0)
    conditional = raw.copy(); conditional[:, :5] = 0.
    return goal, raw, conditional


def project_expectation(state, goal, extra):
    numerator = metric(state, goal, extra)
    denominator = metric(state, goal, goal)
    ratio = np.divide(np.minimum(numerator, 0.), denominator,
                      out=np.zeros_like(numerator), where=denominator > 0)
    result = extra-ratio[:, None]*goal
    return result


def directions(state, categorical, methods, penalty=5.):
    goal, raw, conditional = natural_components(state, categorical)
    expectation = project_expectation(state, goal, raw)
    corrected = project_expectation(state, goal, conditional)
    # ker(I_X) is exactly the control tangent here, since both velocity
    # families are identifiable and sampled independently of control.
    distribution = raw.copy(); distribution[:, :5] = 0.
    exclusion = np.zeros_like(goal)
    for name, signal in [('N1', raw), ('N2', conditional), ('N3', expectation),
                         ('N4', corrected), ('N5', distribution)]:
        exclusion[methods == name] = signal[methods == name]
    return goal+penalty*exclusion, exclusion


def categorical_kl(probabilities, delta_logits):
    anchor = np.take_along_axis(delta_logits, probabilities.argmax(-1)[:, None], axis=-1)
    centered = delta_logits-anchor
    increment = (probabilities*np.expm1(centered)).sum(-1)
    result = _log1p_minus_x(increment)+(probabilities*_expm1_minus_x(centered)).sum(-1)
    return np.maximum(result, 0.)


def kl(state, delta):
    return categorical_kl(state['pv'], delta[:, :5])+categorical_kl(state['pu'], delta[:, 5:6]*U)


def bounded_update(theta, state, direction, rate=.1, ceiling=1e-5, cap=.1):
    magnitude = np.max(abs(direction), axis=-1)
    upper = np.minimum(rate, np.divide(cap, magnitude, out=np.full_like(magnitude, rate), where=magnitude > 0))
    lower = np.zeros_like(upper)
    # Do not amplify tiny gradients to spend a KL budget: the common .1 rate
    # and .1 canonical increment are maxima; KL is an upper bound only.
    initial = theta+upper[:, None]*direction-theta
    limited = kl(state, initial) > ceiling
    for _ in range(34 if limited.any() else 0):
        middle = (lower+upper)/2
        under = kl(state, theta+middle[:, None]*direction-theta) <= ceiling
        lower = np.where(under & limited, middle, lower)
        upper = np.where(~under & limited, middle, upper)
    rates = np.where(limited, lower, upper)
    next_theta = theta+rates[:, None]*direction
    # Gauge fixing leaves distribution unchanged; the supplied directions
    # already have zero first logit, so no cancellation is introduced.
    return next_theta, rates


def score_fisher_decomposition(theta, power=2):
    """Enumerate 25 (v,u) pairs for independent evidence of I=I_X+I_perp."""
    s = statistics(np.asarray(theta)[None], np.array([power]))
    pv, pu = s['pv'][0], s['pu'][0]
    zx = np.column_stack((np.eye(5)[:, 1:]-pv[1:], np.zeros(5)))
    zperp = np.zeros((5, 5)); zperp[:, -1] = U-pu@U
    z = zx[:, None, :]+zperp[None, :, :]
    weights = pv[:, None]*pu[None, :]
    fisher = np.einsum('ij,ija,ijb->ab', weights, z, z)
    ix = np.einsum('i,ia,ib->ab', pv, zx, zx)
    ip = np.einsum('j,ja,jb->ab', pu, zperp, zperp)
    cost = V[:, None]**power*Q[None, :]
    ge = -np.einsum('ij,ij,ija->a', weights, cost, z)
    conditional = -np.einsum('ij,ij,ija->a', weights, cost-V[:, None]**power*(pu@Q), z)
    residual = -np.einsum('ij,ij,ja->a', weights, cost, zperp)
    return fisher, ix, ip, ge, conditional, residual
