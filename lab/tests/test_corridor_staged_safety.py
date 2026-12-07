"""Check optimizer-restart controls, unchanged constrained rule, and KL-only control."""
import copy
import unittest
from pathlib import Path
import tomllib
import torch
from studies.reward_design.risky_corridor.staged_safety import learner as new
from studies.reward_design.risky_corridor.staged_safety.run_experiment import origins,ROOT,schedule
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import load
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor


class Scope(unittest.TestCase):
    def test_complete_schedule_and_hashes(self):
        cfg=tomllib.loads(Path('studies/reward_design/risky_corridor/staged_safety/config.toml').read_text())
        self.assertEqual(len(schedule(cfg,'primary')),50)
        self.assertEqual(len(schedule(cfg,'kl')),60)
        self.assertEqual(len(list(origins())),10)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA actual update required')
class CUDA(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=tomllib.loads(Path('studies/reward_design/risky_corridor/staged_safety/config.toml').read_text())
        self.cfg['candidate_episodes']=100
        self.sources={r['origin']:r for r in origins() if r['seed']==0}

    def prepared(self,origin):
        p=new.Policy().cuda();load(p,ROOT/self.sources[origin]['checkpoint'])
        a=torch.optim.Adam(new.actor_parameters(p),lr=.0003);c=torch.optim.Adam(p.critic.parameters(),lr=.0003)
        self.assertFalse(a.state);self.assertFalse(c.state)
        return p,a,c

    def test_continuation_reset_matches_existing_rules(self):
        for origin,method,old_method,weight in [('R0','T0','A0',0.),('P10','T4','A2',10.)]:
            p,a,c=self.prepared(origin);q=copy.deepcopy(p)
            qa=torch.optim.Adam(new.actor_parameters(q),lr=.0003);qc=torch.optim.Adam(q.critic.parameters(),lr=.0003)
            torch.manual_seed(47);data=new.collect(p,DisturbedCorridor(128,'cuda:0',1,.8))
            torch.manual_seed(99);new.update(p,a,c,data,method,self.cfg,{},101)
            torch.manual_seed(99);new.prior.update(q,qa,qc,data,old_method,dict(self.cfg,failure_penalty=weight),{},101)
            torch.testing.assert_close(new.flatten(new.actor_parameters(p)),new.flatten(new.actor_parameters(q)),rtol=0,atol=0)

    def test_constrained_rule_kept_unchanged(self):
        p,a,c=self.prepared('R0');q=copy.deepcopy(p)
        qa=torch.optim.Adam(new.actor_parameters(q),lr=.0003);qc=torch.optim.Adam(q.critic.parameters(),lr=.0003)
        data=new.collect(p,DisturbedCorridor(128,'cuda:0',2,.8))
        torch.manual_seed(13);one=new.update(p,a,c,data,'T2',self.cfg,{},103)
        torch.manual_seed(13);two=new.prior.update(q,qa,qc,data,'A4',self.cfg,{},103)
        torch.testing.assert_close(one[1],two[1],rtol=0,atol=0)

    def test_goal_only_kl_control_actual_allocation_update(self):
        p,a,c=self.prepared('R0');data=new.collect(p,DisturbedCorridor(128,'cuda:0',3,.8))
        stats,delta,_,_=new.update(p,a,c,data,'GR',self.cfg,{},105)
        self.assertEqual(stats['candidate_episodes'],0)
        self.assertEqual(stats['recovery'],0)
        self.assertLessEqual(stats['accepted_kl'],.001)
        self.assertGreater(float(delta.norm()),0.)
        self.assertGreater(torch.cuda.memory_allocated(),0)


if __name__=='__main__':unittest.main()
