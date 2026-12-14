import unittest,copy,tomllib,tempfile
from pathlib import Path
import torch,numpy as np
from studies.reward_design.risky_corridor.pbrs_control import learner as l
from studies.reward_design.risky_corridor.pbrs_control.run_experiment import HERE,optimizers,train,specifications
from studies.reward_design.risky_corridor.pbrs_mechanism import learner as old
from studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment import optimizers as old_optimizers


class Control(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_position_initialization_and_separate_optimizer_parity(self):
        torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['epochs']=1
        torch.manual_seed(30);p=l.Policy().cuda();q=copy.deepcopy(p)
        torch.manual_seed(30);position=l.Policy(True,True).cuda()
        torch.testing.assert_close(old.flatten(old.actor_parameters(p)),old.flatten(old.actor_parameters(position)),atol=0,rtol=0)
        obs=torch.randn(128,9,device='cuda');time=torch.ones(128,device='cuda');s=torch.rand(128,device='cuda')
        for name in ['critic','auxiliary_critic']:
            torch.testing.assert_close(getattr(p,name)(l.critic_input(obs,time,s,False)),getattr(position,name)(l.critic_input(obs,time,s,True)),atol=1e-7,rtol=1e-6)
        torch.manual_seed(81);data=l.collect(p,old.PotentialCorridor(128,30,'S2',cfg));opts=optimizers(p,cfg,1.);a,b=old_optimizers(q,cfg)
        torch.manual_seed(91);l.update(p,opts,data,cfg,2.)
        torch.manual_seed(91);old.update(q,a,b,data,'P1',cfg,2.)
        torch.testing.assert_close(old.flatten(old.actor_parameters(p)),old.flatten(old.actor_parameters(q)),atol=0,rtol=0)
        for name in ['critic','auxiliary_critic']:
            for x,y in zip(getattr(p,name).parameters(),getattr(q,name).parameters()):torch.testing.assert_close(x,y,atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_mixed_value_and_weight_equivalence(self):
        torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['epochs']=1
        torch.manual_seed(30);p=l.Policy().cuda();q=copy.deepcopy(p);data=l.collect(p,old.PotentialCorridor(128,30,'S2',cfg))
        rho=.5;mix=-(1-rho)*data['phi']+rho*data['vh']
        actual=l.base.gae(data['reward'][:,:,1],mix,data['active'],.95)[0]
        expected=rho*l.base.gae(data['reward'][:,:,1],data['vh'],data['active'],.95)[0]
        torch.testing.assert_close(actual,expected,atol=2e-7,rtol=1e-5)
        a=optimizers(p,cfg,1.);b=optimizers(q,cfg,1.);torch.manual_seed(91);l.update(p,a,data,cfg,2.,rho)
        torch.manual_seed(91);l.update(q,b,data,cfg,2*rho,1.)
        torch.testing.assert_close(old.flatten(old.actor_parameters(p)),old.flatten(old.actor_parameters(q)),atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_complete_state_resume(self):
        torch.set_num_threads(1);cfg=tomllib.loads((HERE/'config.toml').read_text());cfg.update(epochs=1,trial_updates=2,evaluation_environments=32,checkpoint_interval=1)
        spec=next(s for s in specifications() if s['tag']=='L3' and s['seed']==30)
        # Temporary artifacts must be inside the run workspace for relative provenance.
        from studies.reward_design.risky_corridor.pbrs_control.run_experiment import ROOT
        parent=ROOT/'runs/corridor-pbrs-control/test-resume';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            full=Path(tmp)/'full';full.mkdir();train(full,cfg,spec)
            resumed=Path(tmp)/'resumed';resumed.mkdir();train(resumed,cfg,dict(spec,resume_step=1),full)
            with np.load(full/'checkpoints/step2.npz') as a,np.load(resumed/'checkpoints/step2.npz') as b:
                for field in a.files:np.testing.assert_array_equal(a[field],b[field])


if __name__=='__main__':unittest.main()
