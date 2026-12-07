import copy,unittest,tomllib
from pathlib import Path
import torch
from studies.reward_design.risky_corridor.safety_timing.environment import BicycleCorridor,make_env
from studies.reward_design.risky_corridor.safety_timing import learner as new
from studies.reward_design.risky_corridor.safety_timing.run_experiment import prefix,ROOT
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import load


class Dynamics(unittest.TestCase):
    def test_bicycle_equation_and_stopped_steering(self):
        env=BicycleCorridor(1,'cpu',0,0.);env.reset(False)
        env.step(torch.tensor([[0.,1.]]));self.assertEqual(float(env.phi[0]),0.)
        env.reset(False);env.v.fill_(6.)
        env.step(torch.tensor([[0.,1.]]))
        expected=6/2*torch.tan(torch.tensor(.6))*.1
        torch.testing.assert_close(env.phi[0],expected)
        torch.testing.assert_close(env.x[0],6*expected.cos()*.1)

    def test_saved_prefixes_include_cold_and_terminal_states(self):
        for step in [0,20,40,60,80,100,120]:
            r=prefix(0,step);self.assertEqual(r['step'],step)
            self.assertEqual(r['executed_steps']==0,step==0)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class CUDA(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=tomllib.loads(Path('studies/reward_design/risky_corridor/safety_timing/config.toml').read_text())

    def prepare(self):
        p=new.Policy().cuda();load(p,ROOT/prefix(0,60)['checkpoint'])
        a=torch.optim.Adam(new.actor_parameters(p),lr=.0003);c=torch.optim.Adam(p.critic.parameters(),lr=.0003)
        self.assertFalse(a.state);self.assertFalse(c.state)
        return p,a,c

    def test_full_budget_exact_previous_cpo_parity(self):
        p,a,c=self.prepare();q=copy.deepcopy(p)
        qa=torch.optim.Adam(new.actor_parameters(q),lr=.0003);qc=torch.optim.Adam(q.critic.parameters(),lr=.0003)
        torch.manual_seed(3);data=new.collect(p,make_env(128,4,self.cfg))
        one=new.update(p,a,c,data,'CPO',self.cfg,{},107)
        two=new.prior.update(q,qa,qc,data,'A4',self.cfg,{},107)
        torch.testing.assert_close(one[1],two[1],rtol=0,atol=0)
        self.assertEqual(one[0]['candidate_episodes'],two[0]['candidate_episodes'])
        self.assertEqual(one[0]['candidate_failures'],two[0]['candidate_failures'])

    def test_zero_and_finite_candidate_budgets(self):
        for budget in [0,128,256]:
            p,a,c=self.prepare();cfg=dict(self.cfg,candidate_episodes=budget)
            data=new.collect(p,make_env(128,5,cfg));before=new.flatten(new.actor_parameters(p)).clone()
            stats,delta,_,_=new.update(p,a,c,data,'CPO',cfg,{},109)
            self.assertTrue(torch.isfinite(delta).all())
            self.assertLessEqual(stats['accepted_kl'],cfg['kl_limit'])
            self.assertEqual(stats['candidate_episodes']==0,budget==0)
            torch.testing.assert_close(delta,new.flatten(new.actor_parameters(p))-before,rtol=0,atol=0)
        self.assertGreater(torch.cuda.memory_allocated(),0)


if __name__=='__main__':unittest.main()
