"""Isolated shallow-terrain/work-cost variant; original environment is unchanged."""
import hashlib
import numpy as np
from Box2D import b2ChainShape,b2FixtureDef
from rl_lab.envs.box2d_locomotion import GROUND_CATEGORY,Box,Circle,_box_vertices
from studies.reward_design.locomotion2d.efficiency_transfer.environment import MeasuredA2


class CostTerrainA2(MeasuredA2):
    def __init__(self,options,rough=False,cost='a3',coefficient=.3):
        assert cost in ['a3','work'] and coefficient>=0
        super().__init__(options)
        self.rough=rough;self.cost_kind=cost;self.coefficient=float(coefficient)
        self.terrain_vertices=np.array([[-50.,-.01],[1000.,-.01]])

    def reset(self,seed):
        if self.rough:
            world=self._world.world
            for body in list(world.bodies):
                if body.type==0:world.DestroyBody(body)
            rng=np.random.default_rng(seed+271000000)
            phase=rng.uniform(0,2*np.pi,2);x=np.arange(-1.,20.0001,.1)
            ramp=np.clip((x-.8)/.5,0,1)
            height=.01*ramp*(.65*np.sin(2*np.pi*x/.5+phase[0])+.35*np.sin(2*np.pi*x/.79+phase[1]))
            self.terrain_vertices=np.column_stack([np.r_[-50.,x,1000.],np.r_[-.01,height-.01,-.01]])
            world.CreateStaticBody(fixtures=b2FixtureDef(shape=b2ChainShape(vertices_chain=[tuple(v) for v in self.terrain_vertices]),
                                  friction=self.robot.friction,categoryBits=GROUND_CATEGORY))
        self.terrain_sha256=hashlib.sha256(self.terrain_vertices.tobytes()).hexdigest()
        return super().reset(seed)

    def ground_height(self,x):
        # Add the same nominal1cm edge skin used in the original ground convention.
        return float(np.interp(x,self.terrain_vertices[:,0],self.terrain_vertices[:,1])+.01)

    def step_detailed(self,action):
        obs,_,term,trunc,info=super().step_detailed(action)
        r=info['raw_reward_terms'];w=self.robot.reward_weights
        a3=-sum(w[k]*r[k] for k in ['torques','dof_acc','action_rate'])*self.control_dt
        work=info['mechanical_abs_work'];goal=r['tracking_lin_vel']*self.control_dt
        cost=a3 if self.cost_kind=='a3' else work
        reward=goal-self.coefficient*cost
        info.update(a3_cost=float(a3),absolute_work_cost=float(work),selected_cost=float(cost),
                    efficiency_penalty=float(self.coefficient*cost),goal_reward=float(goal),
                    ground_height=self.ground_height(info['position']))
        return obs,float(reward),term,trunc,info

    def render(self,width=640,height=360,pixels_per_meter=200.):
        if not self.rough:return super().render(width,height,pixels_per_meter)
        from PIL import Image,ImageDraw
        image=Image.new('RGB',(width,height),(245,245,240));draw=ImageDraw.Draw(image)
        camera=float(self._base.position.x);ground_y=height*.85
        def pixel(point):return ((point[0]-camera)*pixels_per_meter+width/2,ground_y-point[1]*pixels_per_meter)
        vertices=[pixel((x,z+.01)) for x,z in self.terrain_vertices]
        draw.polygon(vertices+[(vertices[-1][0],height),(vertices[0][0],height)],fill=(205,200,185))
        for link in self._links:
            body=self._bodies[link.name];color=(70,110,170) if link.parent is None or link.terminate_on_contact else (90,90,95)
            for shape in link.shapes:
                if isinstance(shape,Circle):
                    x,y=pixel(body.GetWorldPoint(shape.center));radius=shape.radius*pixels_per_meter
                    draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=color)
                else:draw.polygon([pixel(body.GetWorldPoint(v)) for v in _box_vertices(shape)],fill=color)
        return np.asarray(image)
