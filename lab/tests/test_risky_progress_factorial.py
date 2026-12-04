import math
import unittest
from unittest.mock import patch
import numpy as np

from rl_lab.algorithms.risky_progress_skill import initial_parameters,MU,FAILURE,metric,V
from rl_lab.algorithms.risky_progress_skill_sampled import policy
from rl_lab.algorithms.risky_progress_factorial import (
    weighted_estimates,binomial_upper,update,frozen_optimum)


CONFIG=dict(slot_size=64,delta=.05,kl_ceiling=.001,logit_increment_cap=.5,assessment_alpha=.05)


class FactorialTests(unittest.TestCase):
    def test_is_expected_score_covectors_and_common_metric(self):
        theta=initial_parameters();state=policy(theta);p=state['pv'];pu=state['pu']
        # Large fractional expected counts are only used to test the formula;
        # learning itself consumes integer Bernoulli observations.
        n=10**8
        for rho in [0.,.5]:
            b=(1-rho)*p+rho*MU
            counts=np.rint(n*b[:,None]*pu).astype(np.int64)
            failures=np.rint(counts*FAILURE).astype(np.int64)
            raw,skill,diag=weighted_estimates(state,counts,failures,rho)
            direction=np.arange(30).reshape(6,5)/30.;direction-=direction[:,:1]
            conditional=(pu*FAILURE).sum(-1)
            dv=direction[0]-p@direction[0]
            du=direction[1:]-(pu*direction[1:]).sum(-1)[:,None]
            exact_raw=-p@(conditional*dv)-np.sum(p[:,None]*pu*FAILURE*du)
            exact_skill=-np.sum(MU[:,None]*pu*FAILURE*du)
            self.assertAlmostEqual(metric(state,raw,direction,weights=MU),exact_raw,places=6)
            self.assertAlmostEqual(metric(state,skill,direction,weights=MU),exact_skill,places=6)
            np.testing.assert_array_equal(skill[0],0.)
            self.assertAlmostEqual(diag['estimated_actual_cost'],p@conditional,places=6)

    def test_mixture_support_and_weighting(self):
        theta=initial_parameters();theta[0]=[0.,-1000.,-1000.,-1000.,-1000.]
        state=policy(theta);c=np.zeros((5,5),np.uint8);c[0,2]=64;f=np.zeros_like(c)
        _,_,on=weighted_estimates(state,c,f,0.)
        _,_,mix=weighted_estimates(state,c,f,.5)
        self.assertEqual(on['unsupported_reference_mass'],1.)
        self.assertEqual(mix['unsupported_reference_mass'],0.)
        self.assertEqual(on['unobserved_reference_mass'],1.)

    def test_binomial_upper_and_tail_inversion(self):
        self.assertAlmostEqual(binomial_upper(0,64),1-.05**(1/64),places=14)
        self.assertLess(binomial_upper(0,64),.05)
        self.assertGreater(binomial_upper(1,64),.05)
        self.assertEqual(binomial_upper(64,64),1.)
        p=binomial_upper(3,64)
        tail=sum(math.comb(64,j)*p**j*(1-p)**(64-j) for j in range(4))
        self.assertAlmostEqual(tail,.05,places=13)
        self.assertLess(binomial_upper(2,128),.05)
        self.assertGreater(binomial_upper(3,128),.05)

    def test_fixed_accounting_replay_no_oracle_and_freezing(self):
        theta=initial_parameters()
        for rho in [0.,.5]:
            for weight in [0.,1.]:
                final,info=update(theta,np.random.default_rng(3),CONFIG,rho,weight)
                self.assertEqual(info['counts'].sum(),256)
                supplied=list(zip(info['counts'].astype(np.uint8),info['failures'].astype(np.uint8)))
                with patch('rl_lab.algorithms.risky_progress_factorial.draw',side_effect=AssertionError('truth unavailable')):
                    replay,again=update(theta,None,CONFIG,rho,weight,supplied=supplied)
                np.testing.assert_array_equal(final,replay)
                self.assertLessEqual(info['actual_kl'],.001*(1+1e-9))
                self.assertLessEqual(info['reference_kl'],.001*(1+1e-9))
        final,info=update(theta,np.random.default_rng(9),CONFIG,0.,0.,reward=1-abs(V-.75),frozen=True)
        np.testing.assert_array_equal(theta[1:],final[1:])
        np.testing.assert_array_equal(final[:,0],0.)

    def test_frozen_family_optimum(self):
        c=np.array([0.,.02,.01,.2,.02]);reward=1-abs(V-.75)
        optimum,distribution=frozen_optimum(c,reward)
        self.assertLess(optimum,.95)
        self.assertLessEqual(c@distribution,.05+1e-15)
        self.assertAlmostEqual(optimum,reward@distribution)
        # Known optimal mixture of the command and a safe adjacent speed.
        self.assertAlmostEqual(optimum,.75+.25*(.05-.01)/(.2-.01))


if __name__=='__main__':unittest.main()
