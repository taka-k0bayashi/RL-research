import unittest
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor


class CorridorTests(unittest.TestCase):
    def test_stationary_and_absorption(self):
        e=RiskyCorridor(10);e.reset(randomize=False)
        for _ in range(128):
            _,r,i=e.step(torch.zeros(10,2))
            self.assertTrue((r[:,0]==0).all());self.assertTrue((r[:,2]==0).all())
        self.assertTrue(e.alive.all())
        e.reset(randomize=False);e.y[:]=2;e._geometry()
        _,r,_=e.step(torch.zeros(10,2));self.assertTrue((r[:,2]==1).all())
        _,r,_=e.step(torch.ones(10,2));self.assertTrue((r==0).all())

    def test_planar_equations(self):
        e=RiskyCorridor(5);e.reset(randomize=False)
        e.step(torch.tensor([[1.,0.]]*5))
        torch.testing.assert_close(e.x,torch.full((5,),.03));torch.testing.assert_close(e.y,torch.zeros(5))
        torch.testing.assert_close(e.v,torch.full((5,),.3))
        self.assertEqual(e.observation().shape,(5,9))

    def test_feasible_fast_feedback_and_curve_difficulty(self):
        good=RiskyCorridor(100,seed=2);bad=RiskyCorridor(100,seed=2)
        for _ in range(128):
            good.step(good.controller());bad.step(torch.tensor([[1.,0.]]*100))
        self.assertTrue(good.alive.all());self.assertGreater(float(good.s.mean()),60)
        self.assertFalse(bad.alive[bad.course!=0].any())
        self.assertTrue(bad.alive[bad.course==0].any())

    def test_geometry_unwraps_multiple_turns(self):
        e=RiskyCorridor(5);e.reset(randomize=False);e.s[:]=60
        k=e.curvature;safe=torch.where(k==0,torch.ones_like(k),k)
        e.x=torch.where(k==0,e.s,(k*e.s).sin()/safe)
        e.y=torch.where(k==0,torch.zeros_like(k),(1-(k*e.s).cos())/safe)
        e._geometry();torch.testing.assert_close(e.s,torch.full((5,),60.),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(e.d,torch.zeros(5),atol=1e-5,rtol=0)


if __name__=='__main__':unittest.main()
