"""Finite-horizon absorbing MDP; exact path scores via dynamic programming."""
import numpy as np

from rl_lab.algorithms.risky_progress_learning import V, U, Q, moments


def enumerate_mdp(theta, coupling, frozen, horizon=4):
    if horizon < 1:
        raise ValueError('Positive horizon required')
    state = moments(theta, coupling, frozen)
    n, size = len(theta), 4*horizon+1
    alive = np.zeros((n, size)); alive[:, 0] = 1.
    dead = np.zeros_like(alive)
    alive_score = np.zeros((n, size, 2)); dead_score = np.zeros_like(alive_score)
    cov = (state['pu']*(U-state['mean_u'][:, None])*Q).sum(-1)
    for _ in range(horizon):
        new_alive = np.zeros_like(alive); new_alive_score = np.zeros_like(alive_score)
        new_dead, new_dead_score = dead.copy(), dead_score.copy()
        for index, v in enumerate(V):
            pv, q = state['pv'][:, index], state['reference_failure']
            delta = v-state['objective']
            pfail = pv*v*q
            psurvive = pv-pfail
            zfail = np.stack((pv*(v*q*delta-coupling*v*cov), pv*v*cov), -1)
            zall = np.stack((pv*delta, np.zeros(n)), -1)
            zsurvive = zall-zfail
            zfail[frozen, 1] = 0.; zsurvive[frozen, 1] = 0.
            # index is the increment in quarter-speed progress units. Dead
            # trajectories receive neither additional reward nor score terms.
            source = slice(0, size-index); target = slice(index, size)
            new_alive[:, target] += alive[:, source]*psurvive[:, None]
            new_dead[:, target] += alive[:, source]*pfail[:, None]
            new_alive_score[:, target] += (alive_score[:, source]*psurvive[:, None, None]
                + alive[:, source, None]*zsurvive[:, None])
            new_dead_score[:, target] += (alive_score[:, source]*pfail[:, None, None]
                + alive[:, source, None]*zfail[:, None])
        alive, dead, alive_score, dead_score = new_alive, new_dead, new_alive_score, new_dead_score
    probability = alive+dead
    score_mass = alive_score+dead_score
    progress = np.arange(size)/(4*horizon)
    conditional_failure = np.divide(dead, probability, out=np.zeros_like(dead), where=probability > 0)
    gg = (score_mass*progress[None, :, None]).sum(1)
    ge = -dead_score.sum(1)
    gc = (conditional_failure[:, :, None]*score_mass-dead_score).sum(1)
    assert np.max(abs(probability.sum(1)-1)) < 1e-12
    return dict(objective=probability@progress, skill=state['skill'], failure_rate=dead.sum(1),
                gg=gg, ge=ge, gc=gc, reference_failure=state['reference_failure'],
                progress_distribution=probability, conditional_failure=conditional_failure,
                score_mass=score_mass, failure_score_mass=dead_score)
