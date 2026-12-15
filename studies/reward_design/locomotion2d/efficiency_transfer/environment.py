"""Observe existing Box2D substeps without changing the motor/physics update."""
import numpy as np
from rl_lab.envs.box2d_locomotion import Box2DLocomotionEnvironment


class WorldMeter:
    def __init__(self,world,env):self.world=world;self.env=env;self.samples=[]
    def __getattr__(self,name):return getattr(self.world,name)

    def Step(self,dt,velocity_iterations,position_iterations):
        e=self.env;position,before=e.joint_state()
        torque=np.clip(e._kp*(e._measurement_target-position)-e._kd*before,-e._effort,e._effort)
        torque[(abs(before)>e._velocity_limit)&(np.sign(torque)==np.sign(before))]=0.
        self.world.Step(dt,velocity_iterations,position_iterations)
        _,after=e.joint_state()
        square=float(np.sum(torque**2)*dt)
        work=float(np.sum((abs(torque*before)+abs(torque*after))*.5)*dt)
        self.samples.append((square,work))


class MeasuredA2(Box2DLocomotionEnvironment):
    def __init__(self,options):
        super().__init__('a2',options);self._world=WorldMeter(self._world,self)

    def step(self,action):
        action=np.clip(np.asarray(action,dtype=np.float64),-self._action_clip,self._action_clip)
        self._measurement_target=self.default_joint_positions+self.robot.action_scale*action
        self._world.samples=[]
        return super().step(action)

    def step_detailed(self,action):
        result=super().step_detailed(action);info=result[-1]
        assert len(self._world.samples)==self.robot.decimation
        info.update(motor_torque_square=sum(s[0] for s in self._world.samples),mechanical_abs_work=sum(s[1] for s in self._world.samples),
                    substep_energy=np.asarray(self._world.samples),world_velocity=float(self._base.linearVelocity[0]),pitch=float(self._base.angle))
        return result
