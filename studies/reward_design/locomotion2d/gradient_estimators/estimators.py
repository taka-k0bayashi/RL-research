import numpy as np
import torch
from torch import nn

METRICS=['goal','fall','work']
METHODS=['O0','O1','O2','O3','O4']
SIZES=[16,64,128]


def rewards(trace):
    f=trace['features'];r=np.zeros((len(f),3),dtype=np.float64)
    r[:,0]=f[:,9]/10.;r[:,2]=f[:,1]
    r[-1,1]=float(trace['ends'][-1,0])
    return r


def returns_to_go(r):return np.cumsum(r[::-1],axis=0)[::-1].copy()


def gae(r,value,lam):
    assert r.shape==value.shape
    delta=r+np.concatenate([value[1:],np.zeros((1,3))])-value
    result=np.zeros_like(r);carry=np.zeros(3)
    for t in range(len(r)-1,-1,-1):
        carry=delta[t]+lam*carry;result[t]=carry
    return result


def inputs(policy,trace):
    obs=torch.tensor(trace['raw_obs'],dtype=torch.float32,device='cuda')
    remaining=torch.tensor(1.-np.arange(len(obs))/500.,device='cuda',dtype=torch.float32)
    return torch.cat([policy.normalize(obs).detach(),remaining[:,None]],dim=-1)


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(31,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3))


def fit(policy,traces,seed,epochs=16):
    assert len(traces)==128
    # Disjoint96episode fit/32episode validation; no early stopping or B access.
    model=Baseline().cuda();optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5)
    all_x=[inputs(policy,t) for t in traces]
    all_y=[torch.tensor(returns_to_go(rewards(t)),device='cuda',dtype=torch.float32) for t in traces]
    x=torch.cat(all_x[:96]);y=torch.cat(all_y[:96]);valid_x=torch.cat(all_x[96:]);valid_y=torch.cat(all_y[96:])
    mean=y.mean(0);std=y.std(0,correction=0);constant=std<1e-8;scale=std.clamp_min(1e-6)
    target=(y-mean)/scale;gen=torch.Generator(device='cuda').manual_seed(seed+1700000000)
    before=torch.cat([v.detach().flatten() for v in model.parameters()]).clone();updates=0
    for _ in range(epochs):
        for indices in torch.randperm(len(x),device='cuda',generator=gen).split(1024):
            loss=(model.net(x[indices])-target[indices]).square().mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();updates+=1
    delta=float((torch.cat([v.detach().flatten() for v in model.parameters()])-before).norm().item())
    assert delta>0 and updates>0
    def predict(features):
        with torch.no_grad():
            result=model.net(features)*scale+mean
            result[:,constant]=mean[constant]
            return result
    with torch.no_grad():
        fit_rmse=(predict(x)-y).square().mean(0).sqrt().cpu().tolist()
        valid_rmse=(predict(valid_x)-valid_y).square().mean(0).sqrt().cpu().tolist()
    info=dict(actual_device='cuda:0',allocated_bytes=torch.cuda.memory_allocated(),epochs=epochs,updates=updates,
        actual_parameter_delta=delta,fit_episodes=96,validation_episodes=32,fit_steps=len(x),validation_steps=len(valid_x),
        constant_heads=constant.cpu().tolist(),target_mean=mean.cpu().tolist(),target_scale=scale.cpu().tolist(),
        fit_rmse=fit_rmse,validation_rmse=valid_rmse,B_used_for_fit=False)
    state=dict(model=model.state_dict(),mean=mean,scale=scale,constant=constant)
    return predict,state,info


def estimate(score,weighted,totals,method,n,metric):
    if method=='O0':
        y=totals[:n,metric];adv=y-(y.sum()-y)/(n-1)
        return adv@score[:n]/n
    index={'O1':0,'O2':1,'O3':2,'O4':3}[method]
    return weighted[:n,index,metric].mean(0)


def directional_se(score_projection,weighted_projection,totals,method,n,metric):
    if method=='O0':
        # LOO terms are dependent; delete-one jackknife the complete estimator.
        y=totals[:n,metric];z=score_projection[:n];yz=y*z;m=n-1
        leave=(m/(m-1))*((yz.sum()-yz)/m-((y.sum()-y)*(z.sum()-z))/(m*m))
        return float(np.sqrt((n-1)/n*np.square(leave-leave.mean()).sum()))
    index={'O1':0,'O2':1,'O3':2,'O4':3}[method]
    return float(weighted_projection[:n,index,metric].std(ddof=1)/np.sqrt(n))
