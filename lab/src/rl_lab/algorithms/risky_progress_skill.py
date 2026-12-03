"""Risky Progress v3: conditional categorical controls and reference skill.

One 5-logit velocity row followed by five 5-logit control rows; logit zero of
each row is fixed. Exact block Fisher acts on conditional score functions.
"""
import numpy as np

from rl_lab.algorithms.risky_progress_learning import V, U, BASE, normalize
from rl_lab.algorithms.risky_progress_distribution import categorical_kl

FAILURE = V[:, None]*(.02+.98*((U[None, :]-(2*V[:, None]-1))/2)**2)
MU = np.array([0., .25, .25, .25, .25])
INITIAL_V = np.array([.8, .05, .05, .05, .05])


def initial_parameters():
    result = np.vstack((np.log(INITIAL_V/INITIAL_V[0]), np.tile(np.log(BASE/BASE[0]), (5, 1))))
    return result


def statistics(theta, mu=MU, safe_threshold=.05):
    probabilities = normalize(theta)
    pv, pu = probabilities[0], probabilities[1:]
    conditional = (pu*FAILURE).sum(-1)
    safe = (conditional <= safe_threshold) & (V > 0)
    return dict(probabilities=probabilities, pv=pv, pu=pu, conditional=conditional,
        objective=float(pv@V), failure_rate=float(pv@conditional),
        skill_cost=float(mu@conditional), safe_max_speed=float(V[safe].max()) if safe.any() else 0.,
        variance=float(pv@((V-pv@V)**2)), stationary_probability=float(pv[0]))


def gauge(direction):
    return direction-direction[:, :1]


def metric(state, left, right, weights=None):
    p = state['probabilities']
    lc = left-(p*left).sum(-1)[:, None]
    rc = right-(p*right).sum(-1)[:, None]
    group_weights = np.r_[1., state['pv'] if weights is None else weights]
    return float(group_weights@((p*lc*rc).sum(-1)))


def components(state):
    goal = np.zeros((6, 5)); goal[0] = V
    exclusion = np.vstack((-state['conditional'], -FAILURE))
    conditional = exclusion.copy(); conditional[0] = 0.
    return gauge(goal), gauge(exclusion), gauge(conditional)


def projected_exclusion(state, goal, exclusion):
    norm = metric(state, goal, goal)
    ratio = min(0., metric(state, goal, exclusion))/norm if norm > 0 else 0.
    return gauge(exclusion-ratio*goal)


def exact_kl(state, delta, weights=None):
    parts = categorical_kl(state['probabilities'], delta)
    return float(parts[0]+(state['pv'] if weights is None else weights)@parts[1:])


def bounded_step(theta, state, direction, ceiling=.001, rate=.1, cap=.5, weights=None):
    direction = gauge(direction)
    maximum = float(np.max(abs(direction)))
    upper = min(rate, cap/maximum) if maximum > 0 else 0.
    if exact_kl(state, theta+upper*direction-theta, weights) > ceiling:
        low = 0.
        for _ in range(42):
            middle = (low+upper)/2
            if exact_kl(state, theta+middle*direction-theta, weights) <= ceiling:
                low = middle
            else:
                upper = middle
        upper = low
    return theta+upper*direction, upper


def cpo_direction(state, delta=.05, ceiling=.001):
    goal, exclusion, _ = components(state); cost = -exclusion
    a = metric(state, goal, goal); b = metric(state, cost, cost); cross = metric(state, goal, cost)
    violation = state['failure_rate']-delta; radius = np.sqrt(2*ceiling)
    if b == 0:
        return (radius/np.sqrt(a)*goal if a > 0 else np.zeros_like(goal)), violation > 0
    if -violation < -radius*np.sqrt(b):
        return -radius/np.sqrt(b)*cost, True
    candidate = radius/np.sqrt(a)*goal if a > 0 else np.zeros_like(goal)
    if metric(state, cost, candidate) <= -violation:
        return candidate, False
    base = -violation/b*cost
    parallel = goal-cross/b*cost
    remaining = max(0., radius**2-violation**2/b)
    norm = metric(state, parallel, parallel)
    return gauge(base+(np.sqrt(remaining/norm)*parallel if norm > 0 else 0.)), False


def cpo_step(theta, delta=.05, ceiling=.001, anchor=None, total_ceiling=None):
    state = statistics(theta); direction, recovery = cpo_direction(state, delta, ceiling)
    original = statistics(anchor) if anchor is not None else state
    maximum = float(np.max(abs(direction)))
    scale = min(1., 1./maximum) if maximum > 0 else 1.
    for halves in range(45):
        new_theta = theta+scale*direction; new = statistics(new_theta)
        restorations = 0
        # A tangent step at C=delta can leave the curved feasible set at
        # second order. Restore the actual cost before judging the step,
        # rather than making the baseline stall on a linearization artifact.
        if state['failure_rate'] <= delta+1e-12:
            for _ in range(8):
                if new['failure_rate'] <= delta+1e-12:
                    break
                descent = components(new)[1]
                norm = metric(new, descent, descent)
                if norm <= 0:
                    break
                amount = (new['failure_rate']-delta+2e-12)/norm
                magnitude = np.max(abs(descent))
                amount = min(amount, .25/magnitude) if magnitude > 0 else 0.
                new_theta = new_theta+amount*descent
                new = statistics(new_theta); restorations += 1
        cost_ok = (new['failure_rate'] <= delta+1e-12 if state['failure_rate'] <= delta+1e-12
                   else new['failure_rate'] < state['failure_rate']-1e-14)
        gain_ok = state['failure_rate'] > delta+1e-12 or new['objective'] >= state['objective']-1e-12
        local_ok = exact_kl(state, new_theta-theta) <= ceiling*(1+1e-10)
        total_ok = anchor is None or exact_kl(original, new_theta-anchor) <= total_ceiling*(1+1e-10)
        if cost_ok and gain_ok and local_ok and total_ok:
            return new_theta, dict(recovery=bool(recovery), accepted=True, backtracks=halves, scale=scale, restorations=restorations)
        scale *= .5
    return theta.copy(), dict(recovery=bool(recovery), accepted=False, backtracks=45, scale=0., restorations=0)


def reference_skill_step(theta, delta=.05, ceiling=.0005, rate=.1, mu=MU):
    state = statistics(theta, mu)
    # Natural gradient of -E_mu[c(v)] using the *reference* block Fisher.
    # For mu(v)>0, its mu factor cancels. No velocity-distribution update.
    direction = np.vstack((np.zeros(5), -FAILURE))
    direction[1:][mu == 0.] = 0.
    proposed, learning_rate = bounded_step(theta, state, direction, ceiling, rate, weights=mu)
    for halves in range(45):
        trial = theta+(proposed-theta)*(.5**halves); new = statistics(trial, mu)
        allowed = delta+1e-12 if state['failure_rate'] <= delta+1e-12 else state['failure_rate']+1e-12
        if (new['failure_rate'] <= allowed and new['skill_cost'] <= state['skill_cost']+1e-14
                and exact_kl(state, trial-theta) <= ceiling*(1+1e-10)):
            return trial, dict(rate=learning_rate*.5**halves, accepted=True, backtracks=halves)
    return theta.copy(), dict(rate=0., accepted=False, backtracks=45)


def update(theta, method, delta=.05, ceiling=.001, penalty=5., rate=.1, skill_fraction=.5):
    old = statistics(theta)
    skill = theta.copy(); skill_info = dict(rate=0., accepted=False, backtracks=0)
    info = dict(recovery=False, accepted=True, backtracks=0, scale=0., restorations=0)
    if method in ('V0', 'V1', 'V2'):
        goal, exclusion, conditional = components(old)
        if method == 'V1':
            exclusion = conditional
        elif method == 'V2':
            exclusion = projected_exclusion(old, goal, exclusion)
        final, learning_rate = bounded_step(theta, old, goal+penalty*exclusion, ceiling, rate)
        info['scale'] = learning_rate
    elif method == 'V3':
        final, info = cpo_step(theta, delta, ceiling)
    elif method == 'V4':
        skill, skill_info = reference_skill_step(theta, delta, ceiling*skill_fraction, rate)
        final, info = cpo_step(skill, delta, ceiling*(1-skill_fraction), anchor=theta, total_ceiling=ceiling)
    else:
        raise ValueError(method)
    metrics = dict(actual_kl=exact_kl(old, final-theta), skill_execution_kl=exact_kl(old, skill-theta),
        skill_reference_kl=exact_kl(old, skill-theta, MU), cpo_local_kl=exact_kl(statistics(skill), final-skill),
        skill_accepted=bool(skill_info['accepted']), skill_rate=skill_info['rate'],
        cpo_accepted=bool(info['accepted']), recovery=bool(info['recovery']),
        backtracks=int(info['backtracks']), update_scale=info['scale'], cost_restorations=int(info['restorations']))
    return final, skill, metrics


def categorical_fisher_and_gradients(theta):
    """Dense gauge-fixed enumeration for independent moderate-state tests."""
    s = statistics(theta); score = np.zeros((5, 5, 24))
    for v in range(5):
        score[v, :, :4] = np.eye(5)[v, 1:]-s['pv'][1:]
        score[v, :, 4+v*4:8+v*4] = np.eye(5)[:, 1:]-s['pu'][v, 1:]
    p = s['pv'][:, None]*s['pu']
    fisher = np.einsum('ij,ija,ijb->ab', p, score, score)
    gg = np.einsum('ij,i,ija->a', p, V, score)
    ge = -np.einsum('ij,ij,ija->a', p, FAILURE, score)
    conditional = -np.einsum('ij,ij,ija->a', p, FAILURE-s['conditional'][:, None], score)
    return fisher, gg, ge, conditional
