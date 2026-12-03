"""Finite-data v3 updates. True failure probabilities occur only in draw()."""
import numpy as np

from rl_lab.algorithms.risky_progress_learning import V, normalize
from rl_lab.algorithms.risky_progress_skill import (
    MU, metric, gauge, exact_kl, bounded_step, projected_exclusion)


def policy(theta):
    p = normalize(theta)
    return dict(probabilities=p, pv=p[0], pu=p[1:], objective=float(p[0]@V))


def draw(theta, rng, size=64, reference=False):
    # This is the simulator, not a learning-rule oracle.
    from rl_lab.algorithms.risky_progress_skill import FAILURE
    state = policy(theta)
    weights = MU if reference else state['pv']
    counts = rng.multinomial(size, (weights[:, None]*state['pu']).ravel()).reshape(5, 5)
    failures = rng.binomial(counts, FAILURE)
    return counts, failures


def estimates(state, counts, failures, reference=False):
    """Exact known-policy Fisher inverse applied to sampled score gradients.

    Conditional correction uses same-speed leave-one-out; singleton=zero.
    No true conditional failure table or estimated coverage prior is supplied.
    """
    size = counts.sum(); weights = MU if reference else state['pv']
    joint = weights[:, None]*state['pu']
    raw = np.zeros((6, 5))
    raw[0] = np.divide(-failures.sum(-1)/size, weights, out=np.zeros(5), where=weights > 0)
    raw[1:] = np.divide(-failures/size, joint, out=np.zeros((5,5)), where=joint > 0)
    if reference:
        raw[0] = 0.
    conditional = np.zeros_like(raw)
    group_n, group_f = counts.sum(-1), failures.sum(-1)
    centered = group_n[:, None]*failures-group_f[:, None]*counts
    numerator = np.divide(-centered, (group_n-1)[:, None]*size,
                          out=np.zeros((5,5)), where=(group_n > 1)[:, None])
    conditional[1:] = np.divide(numerator, joint, out=np.zeros((5,5)), where=joint > 0)
    return gauge(raw), gauge(conditional)


def local_direction(state, goal, cost, violation, ceiling):
    a = metric(state, goal, goal); b = metric(state, cost, cost); cross = metric(state, goal, cost)
    radius = np.sqrt(2*ceiling)
    if b == 0.:
        return (radius/np.sqrt(a)*goal if a > 0 else np.zeros_like(goal)), violation > 0
    if -violation < -radius*np.sqrt(b):
        return -radius/np.sqrt(b)*cost, True
    unconstrained = radius/np.sqrt(a)*goal if a > 0 else np.zeros_like(goal)
    if metric(state, cost, unconstrained) <= -violation:
        return unconstrained, False
    base = -violation/b*cost; parallel = goal-cross/b*cost
    remaining = max(0., radius**2-violation**2/b); norm = metric(state, parallel, parallel)
    return gauge(base+(np.sqrt(remaining/norm)*parallel if norm > 0 else 0.)), False


def proposed_cpo(theta, counts, failures, config, anchor=None):
    state = policy(theta); goal = np.zeros((6,5)); goal[0] = V
    raw, _ = estimates(state, counts, failures)
    empirical_cost = failures.sum()/counts.sum()
    budget = config['kl_ceiling']*(1-config['skill_budget_fraction']) if anchor is not None else config['kl_ceiling']
    direction, recovery = local_direction(state, goal, -raw, empirical_cost-config['delta'], budget)
    maximum = np.max(abs(direction)); scale = min(1., .5/maximum) if maximum > 0 else 1.
    for _ in range(45):
        candidate = theta+scale*direction
        if exact_kl(state, candidate-theta) <= budget*(1+1e-10):
            if anchor is None or exact_kl(policy(anchor), candidate-anchor) <= config['kl_ceiling']*(1+1e-10):
                return candidate, recovery
        scale *= .5
    return theta.copy(), recovery


def update(theta, method, rng, config, supplied=None):
    """Four fixed 64-observation slots, including both candidate assessments.

    supplied counts replay every decision without resampling. Simulator truth
    cannot enter a gradient or acceptance check except via Bernoulli outcomes.
    """
    all_counts = []; all_failures = []
    def sample(point, reference=False):
        slot = len(all_counts)
        c, f = draw(point, rng, config['slot_size'], reference) if supplied is None else supplied[slot]
        # Archived counts may use uint8, while LOO covariance differences
        # are signed. Promote before any subtraction or group products.
        c, f = np.asarray(c, dtype=np.int64), np.asarray(f, dtype=np.int64)
        assert c.shape == (5,5) and f.shape == (5,5)
        assert c.sum() == config['slot_size'] and (f >= 0).all() and (f <= c).all()
        all_counts.append(c); all_failures.append(f)
        return c, f
    old = policy(theta); goal = np.zeros((6,5)); goal[0] = V
    first_counts, first_f = sample(theta, reference=method == 'V4')
    skill = theta.copy(); skill_accepted = False
    if method == 'V4':
        reference, _ = estimates(old, first_counts, first_f, reference=True)
        skill, _ = bounded_step(theta, old, reference, config['kl_ceiling']*config['skill_budget_fraction'],
                                config['nominal_rate'], weights=MU)
        # The same skill step must obey an execution KL bound too.
        for _ in range(45):
            if exact_kl(old, skill-theta) <= config['kl_ceiling']*config['skill_budget_fraction']*(1+1e-10):
                break
            skill = theta+(skill-theta)*.5
    _, first_assess = sample(skill)
    if method == 'V4':
        skill_accepted = first_assess.sum()/config['slot_size'] <= config['delta']
        if not skill_accepted:
            skill = theta.copy()
    second_counts, second_f = sample(skill)
    recovery = False
    if method in ['V0','V1','V2']:
        raw, conditional = estimates(old, first_counts+second_counts, first_f+second_f)
        exclusion = conditional if method == 'V1' else raw
        if method == 'V2':
            exclusion = projected_exclusion(old, goal, raw)
        proposal, _ = bounded_step(theta, old, goal+config['penalty']*exclusion,
                                   config['kl_ceiling'], config['nominal_rate'])
    else:
        c = second_counts if method == 'V4' else first_counts+second_counts
        f = second_f if method == 'V4' else first_f+second_f
        proposal, recovery = proposed_cpo(skill, c, f, config, anchor=theta if method == 'V4' else None)
    _, final_assess = sample(proposal)
    accepted = method not in ['V3','V4'] or final_assess.sum()/config['slot_size'] <= config['delta']
    # A rejected final proposal retains an already-assessed skill substep.
    final = proposal if accepted else skill
    assert exact_kl(old, final-theta) <= config['kl_ceiling']*(1+1e-9)
    counts = np.stack(all_counts); failures = np.stack(all_failures)
    return final, dict(counts=counts, failures=failures, skill=skill,
        actual_kl=exact_kl(old, final-theta), skill_accepted=bool(skill_accepted),
        proposal_accepted=bool(accepted), recovery=bool(recovery),
        assessment_skill=float(first_assess.sum()/config['slot_size']),
        assessment_final=float(final_assess.sum()/config['slot_size']), observations=int(counts.sum()))
