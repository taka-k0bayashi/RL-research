import copy,tomllib,unittest
import torch
from studies.reward_design.risky_corridor.pbrs_mechanism import learner as l
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import HERE,optimizers


class Mechanism(unittest.TestCase):
    def test_mc_signal_is_state_baseline(self):
        active=torch.ones(3,1,dtype=torch.bool);phi=torch.tensor([[0.],[.3],[.8]])
        data=dict(active=active,phi=phi,next_phi=torch.tensor([[.3],[.8],[0.]]),vh=torch.zeros_like(phi),vg=torch.zeros_like(phi),
            reward=torch.stack([torch.zeros_like(phi),torch.tensor([[.3],[.5],[-.8]]),torch.zeros_like(phi)],-1))
        cfg=dict(gae_lambda=.95,auxiliary_target_lambda=.95)
        torch.testing.assert_close(l.signals(data,'P4',cfg)['ah'],-phi,atol=1e-7,rtol=0)
        self.assertGreater(float(l.signals(data,'P3',cfg)['ah'][0]),0.)
        self.assertEqual(float(l.signals(data,'P5',cfg)['ah'].abs().max()),0.)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_p1_update_matches_old_and_p5_matches_p0(self):
        torch.set_num_threads(1);torch.manual_seed(30)
        cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['epochs']=1
        p=l.Policy().cuda();data=l.collect(p,l.PotentialCorridor(128,100030,'S2',cfg))
        branches=[copy.deepcopy(p) for _ in range(4)]
        for index,method in enumerate(['P1','old','P0','P5']):
            branch=branches[index];actor,critic=optimizers(branch,cfg);torch.manual_seed(321)
            if method=='old':l.old.update(branch,actor,critic,data,2.,cfg)
            else:l.update(branch,actor,critic,data,method,cfg)
        for left,right in [(0,1),(2,3)]:
            torch.testing.assert_close(l.flatten(l.actor_parameters(branches[left])),l.flatten(l.actor_parameters(branches[right])),atol=0,rtol=0)
            for x,y in zip(branches[left].critic.parameters(),branches[right].critic.parameters()):torch.testing.assert_close(x,y,atol=0,rtol=0)
        a=l.signals(data,'P1',cfg);b=l.signals(data,'P2',cfg)
        torch.testing.assert_close(a['th'],b['th'],atol=0,rtol=0)
        self.assertGreater(float((l.flatten(l.actor_parameters(branches[0]))-l.flatten(l.actor_parameters(p))).norm()),0.)
        self.assertGreater(torch.cuda.memory_allocated(),0)


if __name__=='__main__':unittest.main()
