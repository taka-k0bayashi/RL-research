import copy,tempfile,tomllib,unittest
from pathlib import Path
from unittest.mock import patch
import torch,numpy as np
from studies.reward_design.risky_corridor.skill_gated_updates import learner as l
from studies.reward_design.risky_corridor.skill_gated_updates.run_experiment import HERE,ROOT,train,optimizers
from studies.reward_design.risky_corridor.reward_integration.environment import IntegratedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients


class Gates(unittest.TestCase):
    def test_delay_only_gates_and_minimum_goal_phase(self):
        cfg=tomllib.loads((HERE/'config.toml').read_text());state=l.initial_state('J4',cfg)
        with patch.object(l,'evaluate',return_value=(dict(success=.9),None)) as ev:
            l.advance(None,'J4',40,state,cfg,70);self.assertIsNone(state['remove_step']);ev.assert_not_called()
            state['seen_successes']=1;l.advance(None,'J4',65,state,cfg,70)
            self.assertEqual(state['remove_step'],65);self.assertIsNone(state['ready_step'])
            l.advance(None,'J4',100,state,cfg,70);ev.assert_not_called()
            result=l.advance(None,'J4',110,state,cfg,70)
            self.assertTrue(result['ready']);self.assertEqual(state['ready_step'],110)
            self.assertEqual(l.controls('J4',111,state,cfg),(0.,'cpo'))
        state=l.initial_state('J6',cfg,seen=1)
        with patch.object(l,'evaluate') as ev:
            l.advance(None,'J6',40,state,cfg,70);l.advance(None,'J6',160,state,cfg,70);ev.assert_not_called()
            self.assertEqual(l.controls('J6',160,state,cfg),(0.,'ppo'))


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class Updates(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.cfg=tomllib.loads((HERE/'config.toml').read_text());self.cfg.update(epochs=1,evaluation_environments=32,checkpoint_interval=1,fixed_mc_weight=5.,fixed_standard_weight=5.)
        torch.manual_seed(80);self.p=l.Policy().cuda();self.data=l.collect(self.p,IntegratedCorridor(128,80,self.cfg))

    def test_zero_weight_parity_and_primal_dual_recurrence(self):
        p=copy.deepcopy(self.p);q=copy.deepcopy(p)
        torch.manual_seed(93);l.mc_update(p,optimizers(p,self.cfg),self.data,self.cfg,2.,0.)
        torch.manual_seed(93);l.old.ppo.update(q,optimizers(q,self.cfg),self.data,self.cfg,2.)
        for k,v in p.state_dict().items():torch.testing.assert_close(v,q.state_dict()[k],atol=0,rtol=0)
        cfg=dict(self.cfg,auxiliary_removal_step=0,constraint_start_step=1);state=l.initial_state('J1',cfg);state['beta']=.25
        sig=l.signals(self.data,cfg,0.);g=score_gradients(self.p,self.data,torch.stack([sig['ag'],sig['ah'],sig['af']])*self.data['active'])
        stats,_=l.update(self.p,optimizers(self.p,cfg),self.data,'J1',1,state,cfg,g,1)
        expected=max(0.,.25+float(self.data['reward'][:,:,2].sum(0).mean())-.15)
        self.assertEqual(stats['beta_used'],.25);self.assertAlmostEqual(state['beta'],expected)
        self.assertEqual(stats['candidate_episodes'],0)

    def test_composite_initialization_copies_without_sharing(self):
        state=l.initial_state('J3',self.cfg);opts=optimizers(self.p,self.cfg)
        l.initialize_composite(self.p,opts,state,'standard')
        for a,b in zip(self.p.critic.parameters(),self.p.combined_critic.parameters()):
            torch.testing.assert_close(a,b,atol=0,rtol=0);self.assertNotEqual(a.data_ptr(),b.data_ptr())
        original=copy.deepcopy(self.p.combined_critic.state_dict())
        with torch.no_grad():next(self.p.critic.parameters()).add_(1.)
        l.initialize_composite(self.p,opts,state,'standard')
        for k,v in original.items():torch.testing.assert_close(v,self.p.combined_critic.state_dict()[k],atol=0,rtol=0)

    def test_exact_resume_preserves_dual_state(self):
        cfg=dict(self.cfg,trial_updates=4,auxiliary_removal_step=1,constraint_start_step=3,common_budget_steps=1000000000)
        parent=ROOT/'runs/corridor-skill-gated-updates/test-resume';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            full=Path(tmp)/'full';full.mkdir();a=train(full,cfg,dict(method='J1',seed=80,cohort='pilot'))
            suffix=Path(tmp)/'suffix';suffix.mkdir();b=train(suffix,cfg,dict(method='J1',seed=80,cohort='pilot'),full,3)
            self.assertEqual(a['final_gate_state'],b['final_gate_state']);self.assertGreater(a['final_gate_state']['beta'],0.)
            with np.load(full/'checkpoints/step4.npz') as x,np.load(suffix/'checkpoints/step4.npz') as y:
                for k in x.files:np.testing.assert_array_equal(x[k],y[k])


if __name__=='__main__':unittest.main()
