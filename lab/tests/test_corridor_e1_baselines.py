import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
import numpy as np
from studies.reward_design.risky_corridor.e1_baselines import learner as new
from studies.reward_design.risky_corridor.e1_baselines.calibration import AuditCorridor,calibrate
from studies.reward_design.risky_corridor.e1_baselines.gradient_audit import cross_dot,suppression_gate
from studies.reward_design.risky_corridor.failure_estimation import learner as old

CFG=dict(gae_lambda=.95,failure_penalty=20.,ppo_clip=.2,actor_clip=.5,critic_clip=.5,entropy=.001,learning_rate=.0003,
    epochs=1,minibatch_size=16,scale_mode='dynamic',fixed_scale=1.,beta=0.,conditional_neighbors=7,disturbance_sigma=.8,calibration_batch=128)


class BaselineTests(unittest.TestCase):
    def setUp(self):self.threads=torch.get_num_threads();torch.set_num_threads(1)
    def tearDown(self):torch.set_num_threads(self.threads)

    def test_beta_minimizer_and_degenerate_case(self):
        x=torch.tensor([[-2.,1.],[-1.,0.],[1.,0.],[2.,-1.]])
        self.assertEqual(new.optimal_beta(x,x)[0],0.)
        self.assertAlmostEqual(new.optimal_beta(x,-x)[0],.5)
        self.assertAlmostEqual(new.optimal_beta(x,torch.zeros_like(x))[0],1.)

    def test_projection_and_zero_goal(self):
        g=torch.tensor([1.,0.]);e=torch.tensor([-2.,3.]);p,active,zero=new.project(g,e)
        torch.testing.assert_close(p,torch.tensor([0.,3.]));self.assertTrue(active);self.assertFalse(zero)
        p,_,zero=new.project(g*0,e);torch.testing.assert_close(p,e);self.assertTrue(zero)

    def test_cross_reference_gate(self):
        refs=np.array([[[1.,0.],[1.,0.]]]*4)
        self.assertAlmostEqual(cross_dot(refs),-19.)
        self.assertTrue(suppression_gate(refs)['suppression_confirmed'])
        refs[:,1]=0;self.assertFalse(suppression_gate(refs)['suppression_confirmed'])

    def test_conditional_entry_requires_full_diagnostic_gate(self):
        from studies.reward_design.risky_corridor.e1_baselines.run_experiment import require_gate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'diagnostics/diagnostics';folder.mkdir(parents=True)
            path=folder/'gate.json';path.write_text(json.dumps(dict(conditional_comparison_authorized=True,pilot=False)))
            require_gate(root/'conditional')
            path.write_text(json.dumps(dict(conditional_comparison_authorized=True,pilot=True)))
            with self.assertRaises(AssertionError):require_gate(root/'conditional')
            path.write_text(json.dumps(dict(conditional_comparison_authorized=False,pilot=False)))
            with self.assertRaises(AssertionError):require_gate(root/'conditional')

    def test_course_distribution_and_conditional_singletons(self):
        a=AuditCorridor(128,seed=1);b=AuditCorridor(1024,seed=2)
        torch.testing.assert_close(torch.bincount(a.course)*8,torch.bincount(b.course))
        p=new.Policy();a=AuditCorridor(4);a.horizon=4;d=new.collect(p,a)
        signal,stats=new.conditional_cost(d,7)
        self.assertEqual(stats['singletons'],4);self.assertEqual(float(signal.abs().sum()),0.)

    def test_mixture_endpoints(self):
        p=new.Policy();env=AuditCorridor(8);env.horizon=4;d=new.collect(p,env);d['vf'].fill_(.2)
        for beta,cost in [(0.,'C4'),(1.,'C1')]:
            torch.testing.assert_close(new.signals(d,'M4',dict(CFG,beta=beta))['af'],old.signals(d,cost,CFG)['af'])

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_updates_and_reused_parity(self):
        torch.manual_seed(8);p=new.Policy().cuda();env=AuditCorridor(8,'cuda:0',3);env.horizon=4;d=new.collect(p,env)
        for method in ['M0','M1','M2','M3','M4','M5','U','Q','P']:
            x=copy.deepcopy(p);torch.manual_seed(5)
            a=torch.optim.Adam(new.actor_parameters(x),lr=.0003);c=torch.optim.Adam(new.critic_parameters(x,method),lr=.0003)
            stats,delta=new.update(x,a,c,d,method,CFG)
            self.assertGreater(stats['actor_delta_norm'],0.)
            self.assertTrue(all(torch.isfinite(v).all() for v in x.parameters()))
            if method in ['M0','M2','M5','U']:
                old_method=new.MAP[method];y=copy.deepcopy(p);torch.manual_seed(5)
                a=torch.optim.Adam(old.actor_parameters(y),lr=.0003);c=torch.optim.Adam(old.critic_parameters(y,old_method),lr=.0003)
                _,dy=old.update(y,a,c,d,old_method,CFG)
                torch.testing.assert_close(delta,dy,rtol=0,atol=0)
                for key in x.state_dict():torch.testing.assert_close(x.state_dict()[key],y.state_dict()[key],rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_calibration_preserves_main_rng(self):
        torch.manual_seed(7);p=new.Policy().cuda()
        before=torch.cuda.get_rng_state().clone();cpu=torch.get_rng_state().clone()
        beta,stats,pairs=calibrate(p,CFG,9187,2)
        self.assertTrue(torch.equal(before,torch.cuda.get_rng_state()));self.assertTrue(torch.equal(cpu,torch.get_rng_state()))
        self.assertEqual(stats['calibration_episodes'],256);self.assertEqual(pairs.shape[:2],(2,2));self.assertTrue(0<=beta<=1)


if __name__=='__main__':unittest.main()
