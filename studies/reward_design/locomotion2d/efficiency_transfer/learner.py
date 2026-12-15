from dataclasses import replace
import torch
from rl_lab.envs.robots2d import make_a2
from rl_lab.algorithms import locomotion_ppo as prior

EFFICIENCY=['torques','dof_acc','action_rate']
COMPONENTS={'C1':['torques'],'C2':['dof_acc'],'C3':['action_rate'],'C4':['dof_acc','action_rate']}


def weights(method):
    original=make_a2().reward_weights
    if method=='C5':return {k:v if k!='torques' else 0. for k,v in original.items()}
    if method=='D4':return original
    keep=['tracking_lin_vel']+COMPONENTS.get(method,[])
    if method in ['D1','D2','D3']:keep+=EFFICIENCY
    factor={'D2':.1,'D3':.3}.get(method,1.)
    return {k:v*(factor if k in EFFICIENCY else 1.) if k in keep else 0. for k,v in original.items()}


def restore(policy,optimizer,source):
    saved=torch.load(source,map_location='cpu',weights_only=True)
    policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
    return saved


def collector(policy,cfg,seed,method):
    # Initialize the new worlds BEFORE restoring a late checkpoint. Restoration
    # overwrites the collector's 16-observation normalizer initialization.
    stream=prior.Collector(policy,cfg,seed+(100 if method.startswith('D') else 0))
    for e in stream.envs:e.robot=replace(e.robot,reward_weights=weights(method))
    return stream
