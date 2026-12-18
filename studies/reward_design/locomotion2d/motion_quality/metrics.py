import numpy as np
from studies.reward_design.locomotion2d.gait_diagnostics.measure import gait_metrics


def difference_rate(value,dt):
    value=np.asarray(value,dtype=np.float64)
    return float(np.square(np.diff(value,axis=0)/dt).sum(axis=1).mean()) if len(value)>1 else None


def high_frequency_fraction(value,dt,cutoff):
    value=np.asarray(value,dtype=np.float64)
    if len(value)<8:return None
    centered=value-value.mean(0);power=abs(np.fft.rfft(centered,axis=0))**2
    weights=np.full(len(power),2.);weights[0]=1.
    if len(value)%2==0:weights[-1]=1.
    power=power.sum(axis=1)*weights;total=power.sum()
    return float(power[np.fft.rfftfreq(len(value),dt)>=cutoff].sum()/total) if total>1e-15 else 0.


def saved_metrics(action,features):
    a=np.asarray(action)[100:];f=np.asarray(features)[100:]
    result=dict(steady_control_steps=len(a),steady_valid=len(a)>=50)
    if len(a)<50:return result
    clipped=np.clip(a,-5.,5.)
    result.update(raw_action_rate=difference_rate(a,.02),clipped_action_rate=difference_rate(clipped,.02),
        action_high_frequency=high_frequency_fraction(clipped,.02,10.),
        pitch_std=float(f[:,7].std()),pitch_mean=float(f[:,7].mean()),
        pitch_difference_rate=difference_rate(f[:,7,None],.02),world_velocity_std=float(f[:,6].std()))
    return result


def quality_metrics(data):
    result=saved_metrics(data['action'],data['features'])
    gait,feet=gait_metrics(data);result.update(gait)
    if not result['steady_valid']:return result
    mean=data['mean'][100:];noise=data['noise'][100:];raw=data['action'][100:]
    dm=np.diff(mean,axis=0)/.02;dn=np.diff(noise,axis=0)/.02
    result.update(mean_action_rate=difference_rate(mean,.02),noise_action_rate=difference_rate(noise,.02),
        mean_noise_cross_rate=float(2*np.sum(dm*dn,axis=1).mean()),
        applied_action_rate=difference_rate(data['applied_action'][100:],.02))
    assert np.isclose(result['raw_action_rate'],result['mean_action_rate']+result['noise_action_rate']+result['mean_noise_cross_rate'],rtol=1e-5,atol=.01)
    torque=data['torque'].reshape(-1,8)[400:];qd=data['qd'].reshape(-1,8)[400:]
    result.update(torque_rate=difference_rate(torque,.005),joint_acceleration=difference_rate(qd,.005),
        joint_jerk=difference_rate(np.diff(qd,axis=0)/.005,.005),
        torque_high_frequency=high_frequency_fraction(torque,.005,20.))
    control_q=data['q'][:,-1];control_qd=data['qd'][:,-1];body=data['body'][:,-1];omega=data['angular_velocity'][:,-1]
    result['pitch_angular_velocity_rms']=float(np.sqrt(np.mean(omega[100:]**2)))
    # Position-free state, fixed physical scales shared across methods/noise levels.
    state=np.c_[control_q/.5,control_qd/5.,body[:,1]/.1,body[:,2],body[:,3],body[:,4]/.2,omega/2.][100:]
    result['recurrence_valid']=len(state)>=200
    if result['recurrence_valid']:
        split=len(state)//2;train=state[:split];test=state[split:]
        lags=np.arange(10,51);values=[float(np.square(train[lag:]-train[:-lag]).mean()) for lag in lags]
        lag=int(lags[np.argmin(values)])
        result.update(recurrence_period=lag*.02,recurrence_fit=float(min(values)),
            recurrence_holdout=float(np.square(test[lag:]-test[:-lag]).mean()))
    return result
