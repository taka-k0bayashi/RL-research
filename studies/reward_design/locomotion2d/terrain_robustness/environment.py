"""Change only terrain amplitude; passively log motor torque and joint velocity."""
import hashlib
import numpy as np
from Box2D import b2ChainShape,b2FixtureDef
from rl_lab.envs.box2d_locomotion import GROUND_CATEGORY
from studies.reward_design.locomotion2d.efficiency_transfer.environment import WorldMeter
from studies.reward_design.locomotion2d.terrain_energy.environment import CostTerrainA2


class AmplitudeA2(CostTerrainA2):
    def __init__(self,options,amplitude):
        assert amplitude in [0.,.01,.02,.03,.05]
        super().__init__(options,rough=amplitude>0)
        self.amplitude=float(amplitude)

    def reset(self,seed):
        observation=super().reset(seed)
        if self.amplitude not in [0.,.01]:
            # Reset does not advance physics. The first0.8m remains the same flat pad.
            vertices=self.terrain_vertices.copy()
            vertices[:,1]=(vertices[:,1]+.01)*(self.amplitude/.01)-.01
            world=self._world.world
            for body in list(world.bodies):
                if body.type==0:
                    world.DestroyBody(body)
            world.CreateStaticBody(fixtures=b2FixtureDef(shape=b2ChainShape(vertices_chain=[tuple(v) for v in vertices]),
                friction=self.robot.friction,categoryBits=GROUND_CATEGORY))
            self.terrain_vertices=vertices
            self.terrain_sha256=hashlib.sha256(vertices.tobytes()).hexdigest()
        return observation


class JointMeter(WorldMeter):
    def Step(self,dt,velocity_iterations,position_iterations):
        env=self.env
        position,before=env.joint_state()
        torque=np.clip(env._kp*(env._measurement_target-position)-env._kd*before,-env._effort,env._effort)
        torque[(abs(before)>env._velocity_limit)&(np.sign(torque)==np.sign(before))]=0.
        super().Step(dt,velocity_iterations,position_iterations)
        _,after=env.joint_state()
        env.joint_samples.append(np.stack([torque,before,after]))


class JointA2(AmplitudeA2):
    def __init__(self,options):
        super().__init__(options,0.)
        self._world=JointMeter(self._world.world,self)
        self.joint_samples=[]

    def step_detailed(self,action):
        self.joint_samples=[]
        result=super().step_detailed(action)
        assert len(self.joint_samples)==4
        return result
