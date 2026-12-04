import copy
import unittest
import torch
from studies.reward_design.risky_corridor.failure_estimation import learner as new
from studies.reward_design.risky_corridor.signal_ablation import learner as old
from rl_lab.envs.risky_corridor import RiskyCorridor

CONFIG = dict(gae_lambda=.95,failure_penalty=20.,ppo_clip=.2,actor_clip=.5,critic_clip=.5,
              entropy=.001,learning_rate=.0003,epochs=2,minibatch_size=16,scale_mode='dynamic',fixed_scale=1.)


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.threads=torch.get_num_threads();torch.set_num_threads(1)

    def tearDown(self):torch.set_num_threads(self.threads)

    def data(self,device='cpu'):
        torch.manual_seed(17)
        p=new.Policy().to(device);env=RiskyCorridor(4,device,9);env.horizon=5
        data=new.collect(p,env)
        data['active'][:]=torch.tensor([[1,1,1,1],[1,1,1,1],[0,1,1,1],[0,0,1,1],[0,0,0,1]],device=device,dtype=torch.bool)
        data['reward'][:,:,2].zero_()
        data['reward'][1,0,2]=1.;data['reward'][3,2,2]=1.
        data['vf'].fill_(.2)
        return p,data

    def test_terminal_failure_formulas(self):
        _,d=self.data();mask=d['active'];length=mask.sum(0)
        f=d['reward'][:,:,2].sum(0)
        for method in ['C0','C1','C2','C3','C4','C5']:
            s=new.signals(d,method,CONFIG)
            self.assertTrue((s['af'][~mask]==0).all())
            if method=='C1':torch.testing.assert_close(s['af'][mask],(f-d['vf'])[mask])
            if method in ['C2','C3']:
                lam=.95 if method=='C2' else 1.
                t=torch.arange(5)[:,None]
                expected=lam**(length[None,:]-1-t)*f[None,:]
                torch.testing.assert_close(s['af'][mask],expected[mask])
            if method=='C4':
                baseline=(f.sum()-f)/(len(f)-1)
                torch.testing.assert_close(s['af'][mask],(f-baseline).expand_as(mask)[mask])

    def test_zero_gate_preserves_critic_target_and_fixed_scale(self):
        _,d=self.data();d['reward'][:,:,2].zero_()
        s0=new.signals(d,'C0',CONFIG);s5=new.signals(d,'C5',CONFIG)
        self.assertGreater(float(s0['af'].abs().sum()),0.)
        self.assertEqual(float(s5['af'].abs().sum()),0.)
        torch.testing.assert_close(s0['tf'],s5['tf'],rtol=0,atol=0)
        for method in ['C0','C1','C2','C3','C4','C5']:
            self.assertEqual(float(new.signals(d,method,dict(CONFIG,scale_mode='fixed'))['scale']),1.)

    def test_reuse_parity_cpu(self):self.parity('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_reuse_parity_cuda(self):self.parity('cuda:0')

    def parity(self,device):
        p,d=self.data(device)
        for c,b in [('C0','B1'),('C4','B3')]:
            x=copy.deepcopy(p);y=copy.deepcopy(p)
            torch.manual_seed(333)
            a=torch.optim.Adam(new.actor_parameters(x),lr=.0003)
            v=torch.optim.Adam(new.critic_parameters(x,c),lr=.0003)
            sx,dx=new.update(x,a,v,d,c,CONFIG)
            torch.manual_seed(333)
            a=torch.optim.Adam(old.actor_parameters(y),lr=.0003)
            v=torch.optim.Adam(old.critic_parameters(y,b),lr=.0003)
            sy,dy=old.update(y,a,v,d,b,CONFIG)
            torch.testing.assert_close(dx,dy,rtol=0,atol=0)
            for k in x.state_dict():torch.testing.assert_close(x.state_dict()[k],y.state_dict()[k],rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_all_cuda_updates_and_adam_delta(self):
        p,d=self.data('cuda:0')
        for scale in ['dynamic','fixed']:
            for method in ['C0','C1','C2','C3','C4','C5']:
                x=copy.deepcopy(p);before=new.flatten(new.actor_parameters(x))
                a=torch.optim.Adam(new.actor_parameters(x),lr=.0003)
                v=torch.optim.Adam(new.critic_parameters(x,method),lr=.0003)
                stats,delta,grads=new.update(x,a,v,d,method,dict(CONFIG,scale_mode=scale),capture=True)
                torch.testing.assert_close(delta,new.flatten(new.actor_parameters(x))-before,rtol=0,atol=0)
                self.assertAlmostEqual(stats['goal_dot_delta'],float(grads[0]@delta),places=6)
                self.assertTrue(all(torch.isfinite(q).all() for q in x.parameters()))
                self.assertGreater(stats['actor_delta_norm'],0)


if __name__=='__main__':unittest.main()
