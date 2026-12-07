"""Independent, frozen-policy beta calibration and matched-course E1 sampling."""
import torch
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.failure_estimation import learner as original
from studies.reward_design.risky_corridor.e1_baselines.learner import optimal_beta


class AuditCorridor(DisturbedCorridor):
    def reset(self,randomize=True):
        super().reset(randomize)
        self.course=torch.arange(self.count,device=self.device)%128%len(self.curves)
        self.curvature=torch.tensor(self.curves,device=self.device)[self.course]
        self._geometry()
        return self.observation()


def collect(policy,count,seed,sigma):
    torch.manual_seed(seed)
    return original.collect(policy,AuditCorridor(count,'cuda:0',seed+100000,sigma))


def calibrate(policy,cfg,seed,batches):
    pairs=[];steps=failures=0
    # Keep calibration samples independent without consuming the main rollout RNG.
    with torch.random.fork_rng(devices=[0]):
        for batch in range(batches):
            data=collect(policy,cfg['calibration_batch'],seed+batch*11,cfg['disturbance_sigma'])
            settings=dict(cfg,scale_mode='fixed',fixed_scale=1.)
            weights=torch.stack([original.signals(data,m,settings)['af'] for m in ['C4','C1']])
            pairs.append(score_gradients(policy,data,weights).double())
            steps+=int(data['active'].sum());failures+=int(data['reward'][:,:,2].sum())
    values=torch.stack(pairs)
    beta,denom=optimal_beta(values[:,0],values[:,1])
    return beta,dict(calibration_batches=batches,calibration_episodes=batches*cfg['calibration_batch'],
        calibration_executed_steps=steps,calibration_allocated_steps=batches*cfg['calibration_batch']*128,
        calibration_failures=failures,beta_denominator=denom),values.detach().cpu().numpy()
