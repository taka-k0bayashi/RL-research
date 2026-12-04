"""Vectorized planar acceleration/turn-rate dynamics on analytic corridors."""
import math
import torch


class RiskyCorridor:
    horizon=128
    dt=.1
    vmax=6.
    acceleration=3.
    turn_rate=1.2
    half_width=1.
    progress_scale=50.
    observation_size=9
    curves=(0.,.04,-.04,.12,-.12)

    def __init__(self,count,device='cpu',seed=0):
        self.count=count;self.device=torch.device(device)
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.reset()

    def reset(self,randomize=True):
        n=self.count;device=self.device
        self.course=torch.arange(n,device=device)%len(self.curves)
        self.curvature=torch.tensor(self.curves,device=device)[self.course]
        self.x=torch.zeros(n,device=device);self.y=torch.zeros_like(self.x);self.phi=torch.zeros_like(self.x)
        if randomize:
            self.y.uniform_(-.1,.1,generator=self.generator);self.phi.uniform_(-.1,.1,generator=self.generator)
        self.v=torch.zeros_like(self.x);self.s=torch.zeros_like(self.x);self.d=self.y.clone()
        self.alive=torch.ones(n,device=device,dtype=torch.bool);self.t=0
        self._geometry()
        return self.observation()

    @staticmethod
    def wrap(angle):return torch.atan2(angle.sin(),angle.cos())

    def _geometry(self):
        k=self.curvature;straight=k==0;safe=torch.where(straight,torch.ones_like(k),k)
        angle=torch.atan2(k*self.x,1-k*self.y)
        delta=self.wrap(angle-self.s*safe)
        position=self.s+delta/safe
        self.s=torch.where(straight,self.x,position)
        radius=torch.sqrt(self.x.square()+(self.y-1/safe).square())
        self.d=torch.where(straight,self.y,(1-safe.abs()*radius)/safe)
        self.heading_error=self.wrap(self.phi-torch.where(straight,torch.zeros_like(k),angle))

    def observation(self):
        # Lookahead center coordinates in the vehicle frame at2 and5 metres.
        k=self.curvature;safe=torch.where(k==0,torch.ones_like(k),k)
        features=[self.v/self.vmax,self.d/self.half_width,self.heading_error.sin(),self.heading_error.cos(),k/.12]
        for distance in [2.,5.]:
            angle=k*(self.s+distance)
            cx=torch.where(k==0,self.s+distance,angle.sin()/safe)
            cy=torch.where(k==0,torch.zeros_like(k),(1-angle.cos())/safe)
            dx=cx-self.x;dy=cy-self.y
            features.extend([(dx*self.phi.cos()+dy*self.phi.sin())/5.,(-dx*self.phi.sin()+dy*self.phi.cos())/5.])
        return torch.stack(features,-1)

    def step(self,action):
        if self.t>=self.horizon:raise RuntimeError('Reset after finite horizon')
        action=action.clamp(-1,1);active=self.alive.clone();before=self.s.clone()
        self.v=torch.where(active,(self.v+action[:,0]*self.acceleration*self.dt).clamp(0,self.vmax),self.v)
        self.phi=torch.where(active,self.wrap(self.phi+action[:,1]*self.turn_rate*self.dt),self.phi)
        self.x+=active*self.v*self.phi.cos()*self.dt;self.y+=active*self.v*self.phi.sin()*self.dt
        self._geometry();failed=active&(self.d.abs()>self.half_width);self.alive&=~failed;self.t+=1
        progress=(self.s-before)*active
        components=torch.stack([progress/self.progress_scale,torch.exp(-.5*(self.d/.4).square())*active/self.horizon,failed.float()],-1)
        info=dict(active=active,failed=failed,progress=progress,speed=self.v*active,
            deviation=self.d.abs()*active,stationary=(self.v<.1)&active,course=self.course)
        return self.observation(),components,info

    def controller(self):
        # Constructive feasibility witness, not a learned policy.
        turn=self.curvature*self.v-2*self.d-3*self.heading_error
        return torch.stack([torch.ones_like(turn),turn/self.turn_rate],-1).clamp(-1,1)
