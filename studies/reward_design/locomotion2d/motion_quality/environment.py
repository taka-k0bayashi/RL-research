import numpy as np
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2
from studies.reward_design.locomotion2d.efficiency_transfer.environment import WorldMeter
from studies.reward_design.locomotion2d.gait_diagnostics.measure import Impulses,FEET


class QualityMeter(WorldMeter):
    def Step(self,dt,velocity_iterations,position_iterations):
        e=self.env;q,before=e.joint_state()
        command=np.clip(e._kp*(e._measurement_target-q)-e._kd*before,-e._effort,e._effort)
        command[(abs(before)>e._velocity_limit)&(np.sign(command)==np.sign(before))]=0.
        if e.tau_seconds:
            self.filtered+=(1-np.exp(-dt/e.tau_seconds))*(command-self.filtered)
            self.filtered=np.clip(self.filtered,-e._effort,e._effort)
            self.filtered[(abs(before)>e._velocity_limit)&(np.sign(self.filtered)==np.sign(before))]=0.
            torque=self.filtered.copy();correction=torque-command
            # The original step already queued command-passive_damping; replace only motor torque.
            for joint,value in zip(e._box2d_joints,correction):
                joint.bodyB.ApplyTorque(-float(value),True);joint.bodyA.ApplyTorque(float(value),True)
        else:torque=command
        e.listener.clear();self.world.Step(dt,velocity_iterations,position_iterations)
        after_q,after=e.joint_state();self.last_torque=torque.copy()
        self.samples.append((float(np.sum(torque**2)*dt),float(np.sum((abs(torque*before)+abs(torque*after))*.5)*dt)))
        contacts=e._contacts()[0];footx=[];slip=[]
        for i,name in enumerate(FEET):
            point=e.sole_position(name);velocity=e._bodies[name].GetLinearVelocityFromWorldPoint(tuple(point))
            footx.append(point[0]);slip.append(abs(velocity[0])*dt*contacts[i])
        b=e._base
        e.quality.append(dict(contacts=contacts.copy(),normal=e.listener.normal.copy(),tangent=e.listener.tangent.copy(),
            footx=footx,slip=slip,body=[b.position.x,b.position.y,b.linearVelocity.x,b.linearVelocity.y,b.angle],
            angular_velocity=b.angularVelocity,q=after_q,qd=after,qd_before=before,torque=torque,torque_command=command))


class QualityA2(AmplitudeA2):
    def __init__(self,options,amplitude,delay_steps=0,tau_seconds=0.):
        super().__init__(options,amplitude)
        self.delay_steps=int(delay_steps);self.tau_seconds=float(tau_seconds)
        self.listener=Impulses();world=self._world.world;assert world.contactListener is None
        world.contactListener=self.listener;self._world=QualityMeter(world,self);self.quality=[]

    def reset(self,seed):
        obs=super().reset(seed);self.queue=[np.zeros(8) for _ in range(self.delay_steps)]
        self._world.filtered=np.zeros(8);self._world.last_torque=np.zeros(8);self.quality=[]
        return obs

    def step(self,action):
        issued=np.clip(np.asarray(action,dtype=np.float64),-self._action_clip,self._action_clip)
        if self.delay_steps:
            self.queue.append(issued.copy());applied=self.queue.pop(0)
        else:applied=issued
        self.applied_action=applied.copy()
        return super().step(applied)

    def _rewards(self,action):
        # Keep reported motor torque consistent with actual filtered torque, not PD command.
        self._torques=self._world.last_torque.copy()
        return super()._rewards(action)

    def step_detailed(self,action):
        self.quality=[];result=super().step_detailed(action)
        assert len(self.quality)==4
        return result
