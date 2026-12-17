"""Passive contact/impulse instrumentation of the frozen Box2D A2 model."""
import numpy as np
from Box2D import b2ContactListener
from studies.reward_design.locomotion2d.efficiency_transfer.environment import MeasuredA2,WorldMeter

FEET=['FL_calf','FR_calf','RL_calf','RR_calf']


class Impulses(b2ContactListener):
    def __init__(self):
        super().__init__();self.clear()

    def clear(self):self.normal=np.zeros(4);self.tangent=np.zeros(4)

    def PostSolve(self,contact,impulse):
        count=contact.manifold.pointCount
        for fixture in [contact.fixtureA,contact.fixtureB]:
            tag=fixture.userData
            if tag and tag[1] and tag[0] in FEET:
                i=FEET.index(tag[0]);self.normal[i]+=sum(impulse.normalImpulses[:count])
                self.tangent[i]+=sum(abs(v) for v in impulse.tangentImpulses[:count])


class GaitMeter(WorldMeter):
    def Step(self,dt,velocity_iterations,position_iterations):
        self.env.listener.clear()
        super().Step(dt,velocity_iterations,position_iterations)
        e=self.env;contacts=e._contacts()[0];footx=[];slip=[]
        for i,name in enumerate(FEET):
            point=e.sole_position(name);velocity=e._bodies[name].GetLinearVelocityFromWorldPoint(tuple(point))
            footx.append(point[0]);slip.append(abs(velocity[0])*dt*contacts[i])
        body=e._base
        e.gait_samples.append(dict(contacts=contacts.copy(),normal=e.listener.normal.copy(),tangent=e.listener.tangent.copy(),
                                   footx=footx,slip=slip,body=[body.position.x,body.position.y,body.linearVelocity.x,body.linearVelocity.y,body.angle]))


class GaitA2(MeasuredA2):
    def __init__(self):
        super().__init__(dict(command_range=[1.,1.],episode_seconds=10.,initial_joint_noise=.05))
        world=self._world.world
        assert world.contactListener is None
        self.listener=Impulses();world.contactListener=self.listener
        self._world=GaitMeter(world,self);self.gait_samples=[]

    def step_detailed(self,action):
        self.gait_samples=[]
        result=super().step_detailed(action)
        assert len(self.gait_samples)==4
        return result


def original_features(info):
    r=info['raw_reward_terms']
    return np.array([info['motor_torque_square'],info['mechanical_abs_work'],r['torques']*.02,
                     r['dof_acc']*.02,r['action_rate']*.02,info['forward_velocity'],info['world_velocity'],
                     info['pitch'],info['position'],r['tracking_lin_vel']*.02,
                     (info['forward_velocity']-1.)**2,(info['world_velocity']-1.)**2])


def debounce(contact,minimum=4):
    """Remove short contact/air runs for cycle counting only; retain raw duty/corr."""
    value=np.asarray(contact,dtype=bool).copy()
    edges=np.r_[0,np.flatnonzero(value[1:]!=value[:-1])+1,len(value)]
    for a,b in zip(edges[:-1],edges[1:]):
        if b-a<minimum and a>0 and b<len(value) and value[a-1]==value[b]:value[a:b]=value[a-1]
    return value


def gait_metrics(data):
    # Remove the initial2s, retaining all remaining observed samples before termination.
    contact=np.asarray(data['contacts']).reshape(-1,4)[400:]
    body=np.asarray(data['body']).reshape(-1,5)[400:]
    footx=np.asarray(data['footx']).reshape(-1,4)[400:]
    normal=np.asarray(data['normal']).reshape(-1,4)[400:]
    slip=np.asarray(data['slip']).reshape(-1,4)[400:]
    rows=[];summary=dict(gait_samples=len(contact))
    if len(contact)<200:
        return dict(summary,gait_valid=False),rows
    summary.update(gait_valid=True,vertical_std=float(body[:,1].std()),vertical_range=float(np.ptp(body[:,1])),
                   vertical_velocity_rms=float(np.sqrt(np.mean(body[:,3]**2))),pitch_rms=float(np.sqrt(np.mean(body[:,4]**2))),
                   front_both_air=float(np.mean(~contact[:,0]&~contact[:,1])),rear_both_air=float(np.mean(~contact[:,2]&~contact[:,3])),
                   all_air=float(np.mean(~contact.any(axis=1))),mean_support_feet=float(contact.sum(axis=1).mean()),
                   normal_impulse=float(normal.sum()),peak_substep_force_proxy=float(normal.max()/.005),
                   p95_substep_force_proxy=float(np.quantile(normal.sum(axis=1)/.005,.95)),slip_distance=float(slip.sum()))
    for name,i,j in [('front_lr',0,1),('rear_lr',2,3),('diagonal_fl_rr',0,3),('diagonal_fr_rl',1,2)]:
        summary['corr_'+name]=float(np.corrcoef(contact[:,i],contact[:,j])[0,1]) if contact[:,i].std()>0 and contact[:,j].std()>0 else None
    for i,name in enumerate(FEET):
        c=debounce(contact[:,i]);touch=np.flatnonzero(~c[:-1]&c[1:])+1
        intervals=np.diff(touch)*.005;lengths=np.diff(footx[touch,i])
        row=dict(foot=name,duty_factor=float(contact[:,i].mean()),touchdowns=len(touch),complete_cycles=len(intervals),
                 cycle_hz=float(1/np.median(intervals)) if len(intervals) else None,
                 stride_length=float(np.median(lengths)) if len(lengths) else None)
        rows.append(row)
    summary['cycle_hz']=float(np.mean([r['cycle_hz'] for r in rows if r['cycle_hz'] is not None])) if any(r['cycle_hz'] is not None for r in rows) else None
    summary['stride_length']=float(np.mean([r['stride_length'] for r in rows if r['stride_length'] is not None])) if any(r['stride_length'] is not None for r in rows) else None
    return summary,rows
