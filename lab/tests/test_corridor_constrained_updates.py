"""Constrained update geometry and parity with published controls."""
import copy
import unittest
import torch
from studies.reward_design.risky_corridor.constrained_updates.optimization import (
    project_halfspaces,critical_weight,cpo_direction,conjugate_gradient)


class Geometry(unittest.TestCase):
    def test_two_active_projection_and_infeasible(self):
        value=project_halfspaces(torch.tensor([-2.,3.]),torch.tensor([[-1.,0.],[0.,1.]]),torch.tensor([0.,1.]))
        torch.testing.assert_close(value,torch.tensor([0.,1.]))
        self.assertIsNone(project_halfspaces(torch.zeros(2),torch.tensor([[1.,0.],[-1.,0.]]),torch.tensor([-1.,-1.])))

    def test_opposing_dependent_constraints_can_be_feasible(self):
        value=project_halfspaces(torch.tensor([2.,1.]),torch.tensor([[1.,0.],[-1.,0.]]),torch.zeros(2))
        torch.testing.assert_close(value,torch.tensor([0.,1.]))

    def test_critical_cap_and_uncertainty(self):
        cfg=dict(failure_penalty=20.,critical_fraction=.9,critical_smoothing=.2)
        g=torch.tensor([1.,0.]);f=torch.tensor([2.,1.])
        weight,info=critical_weight(g,f,20.,cfg,[(g,f),(g,f)])
        self.assertAlmostEqual(weight,.45)
        self.assertGreaterEqual(float(g@(g-weight*f)),0.)
        self.assertEqual(critical_weight(g,f,20.,cfg,[(g,f),(g,-f)])[0],0.)
        self.assertEqual(critical_weight(g*0,f,20.,cfg,[(g,f),(g,f)])[0],0.)

    def test_cpo_active_and_recovery(self):
        g=torch.tensor([1.,1.]);f=torch.tensor([1.,0.])
        d,branch=cpo_direction(g,f,g,f,.1,.1)
        self.assertEqual(branch,'active_cost');self.assertLessEqual(float(f@d)+.1,1e-7)
        self.assertLessEqual(float(d@d)/2,.100001)
        d,branch=cpo_direction(g,f,g,f,1.,.1)
        self.assertEqual(branch,'recovery_infeasible');self.assertLess(float(f@d),0.)

    def test_cg_known_system(self):
        h=torch.tensor([[2.,.5],[.5,1.]])
        b=torch.tensor([1.,2.]);x=conjugate_gradient(lambda v:h@v,b,12)
        torch.testing.assert_close(x,torch.linalg.solve(h,b))


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required for actual training parity')
class CUDA(unittest.TestCase):
    def test_published_controls_and_adam_delta(self):
        import tomllib
        from pathlib import Path
        from studies.reward_design.risky_corridor.constrained_updates import learner as new
        from studies.reward_design.risky_corridor.e1_baselines import learner as old
        from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
        torch.set_num_threads(1)
        cfg=tomllib.loads(Path('studies/reward_design/risky_corridor/constrained_updates/config.toml').read_text())
        cfg['constraint']=.05
        for method,prior in [('A0','U'),('A2','P')]:
            torch.manual_seed(7);p=new.Policy().cuda();q=copy.deepcopy(p)
            actor=torch.optim.Adam(new.actor_parameters(p),lr=.0003)
            critic=torch.optim.Adam(p.critic.parameters(),lr=.0003)
            qa=torch.optim.Adam(old.actor_parameters(q),lr=.0003)
            qc=torch.optim.Adam(q.critic.parameters(),lr=.0003)
            data=old.collect(p,DisturbedCorridor(128,'cuda:0',8,.8))
            before=new.flatten(new.actor_parameters(p))
            torch.manual_seed(17);_,delta,_,_=new.update(p,actor,critic,data,method,cfg,{},99)
            torch.manual_seed(17);old.update(q,qa,qc,data,prior,cfg)
            torch.testing.assert_close(new.flatten(new.actor_parameters(p)),old.flatten(old.actor_parameters(q)),rtol=0,atol=0)
            torch.testing.assert_close(delta,new.flatten(new.actor_parameters(p))-before,rtol=0,atol=0)

    def test_fixed_speed_and_episode_accounting(self):
        from studies.reward_design.risky_corridor.constrained_updates.learner import Policy
        from studies.reward_design.risky_corridor.constrained_updates.evaluation import evaluate
        torch.set_num_threads(1);p=Policy().cuda()
        result,courses=evaluate(p,100,7,.8,1.,fixed_speed=6.)
        self.assertEqual(result['episodes'],sum(c['episodes'] for c in courses))
        self.assertEqual(result['executed_steps'],sum(c['executed_steps'] for c in courses))
        self.assertLessEqual(result['executed_steps'],12800)


if __name__=='__main__':unittest.main()
