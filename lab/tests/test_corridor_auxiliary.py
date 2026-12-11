import copy,unittest
import torch
from studies.reward_design.risky_corridor.auxiliary_rewards import learner as a
from studies.reward_design.risky_corridor.auxiliary_rewards.run_experiment import HERE
from studies.reward_design.risky_corridor.safety_timing.environment import make_env
import tomllib


class Auxiliary(unittest.TestCase):
    def test_schedules(self):
        cfg=dict(updates=120,retention_updates=40,removal_step=60)
        self.assertEqual(a.weight('H2',2.,1,cfg),2.)
        self.assertEqual(a.weight('H2',2.,120,cfg),0.)
        self.assertEqual(a.weight('H3',2.,60,cfg),2.)
        self.assertEqual(a.weight('H3',2.,61,cfg),0.)
        for method in ['H0','H1','H2','H3']:self.assertEqual(a.weight(method,2.,121,cfg),0.)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_post_step_reward_and_absorbing_tail(self):
        cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['disturbance_sigma']=0.
        e=a.AuxiliaryEnvironment(make_env(2,42,cfg));e.env.y[:]=torch.tensor([.2,1.2],device='cuda');e.env._geometry()
        _,r,info=e.step(torch.zeros(2,2,device='cuda'))
        torch.testing.assert_close(r[:,1],-(e.d/e.half_width).square()/128)
        self.assertEqual(int(info['failed'].sum()),1)
        _,r,_=e.step(torch.zeros(2,2,device='cuda'));self.assertEqual(float(r[1,1]),0.)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_zero_weight_matches_existing_r0_actor_and_goal_critic(self):
        torch.set_num_threads(1);torch.manual_seed(29)
        cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['epochs']=1
        p=a.AuxiliaryPolicy().cuda();q=copy.deepcopy(p)
        d=a.collect(p,a.AuxiliaryEnvironment(make_env(128,29,cfg)))
        def opts(policy):
            return (torch.optim.Adam(a.prior.actor_parameters(policy),lr=cfg['learning_rate']),
                torch.optim.Adam([*policy.critic.parameters(),*policy.auxiliary_critic.parameters()],lr=cfg['learning_rate']))
        ao,co=opts(p);bo,do=opts(q);torch.manual_seed(381)
        a.update(p,ao,co,d,0.,cfg);torch.manual_seed(381)
        # Historical R0 trains only the goal critic; extra unused optimizer
        # parameters do not affect it. Its diagnostic work consumes no RNG.
        a.prior.update(q,bo,do,d,'R0',cfg,{},123)
        torch.testing.assert_close(a.prior.flatten(a.prior.actor_parameters(p)),a.prior.flatten(a.prior.actor_parameters(q)),atol=2e-7,rtol=1e-5)
        for left,right in zip(p.critic.parameters(),q.critic.parameters()):torch.testing.assert_close(left,right,atol=2e-7,rtol=1e-5)


if __name__=='__main__':unittest.main()
