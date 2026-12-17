"""Contact accounting and phase-tolerant distances in recorded partial state."""
import numpy as np

SCALES=np.array([.05,.5,.5,.2,.15,.15,.15,.15])
STATE_NAMES=['base_height','world_vx','world_vz','pitch','FL_relative_x','FR_relative_x','RL_relative_x','RR_relative_x']


def contact_components(contact):
    left,right=np.asarray(contact,dtype=float).T
    p,q=left.mean(),right.mean()
    independent=(1-p)*(1-q);covariance=float(np.mean(left*right)-p*q)
    air=float(np.mean((1-left)*(1-right)))
    assert abs(air-independent-covariance)<1e-12
    return dict(left_duty=float(p),right_duty=float(q),duty_component=float(independent),covariance=covariance,both_air=air)


def partial_state(data):
    body=np.asarray(data['body'])[:,-1,:]
    feet=np.asarray(data['footx'])[:,-1,:]-body[:,0,None]
    return np.column_stack([body[:,1:5],feet])


def distances(states,bank):
    assert len(bank)>0 and states.shape[1]==bank.shape[1]==8
    # The state is translation invariant, not a full mechanical state.
    return np.sqrt(np.min(np.mean(((states[:,None,:]-bank[None,:,:])/SCALES)**2,axis=-1),axis=1))


def phase_return(reference,states,fallen,threshold=1.):
    if len(reference)!=500 or len(states)<=250:
        return dict(assessable=False,returned=None,return_seconds=None,mean_post_distance=None)
    bank=reference[100:250]  # Only2–5s of the undisturbed trajectory.
    d=distances(states[250:],bank);found=None
    for end in range(50,min(151,len(d)+1)):
        if np.all(d[end-50:end]<=threshold):found=end*.02;break
    survived=len(states)==500 and not fallen
    return dict(assessable=True,returned=bool(found is not None and survived),
                return_seconds=found if found is not None and survived else None,
                mean_post_distance=float(d.mean()))


def check_definitions():
    t=np.arange(500);phase=2*np.pi*t/25
    state=np.column_stack([.6+.02*np.sin(phase),1+.1*np.cos(phase),.1*np.cos(phase),.1*np.sin(phase),
                           .2*np.sin(phase),-.2*np.sin(phase),-.2*np.sin(phase),.2*np.sin(phase)])
    shifted=np.roll(state,7,axis=0)
    assert distances(shifted,state[100:250]).max()<1e-10
    assert phase_return(state,shifted,False)['returned']
    changed=shifted.copy();changed[:,0]+=.2;changed[:,1]+=1.
    assert not phase_return(state,changed,False)['returned']
    assert not phase_return(state,shifted,True)['returned']
    assert not phase_return(state,shifted[:250],False)['assessable']
    paired=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=bool)
    assert contact_components(paired)['covariance']==0.
    return dict(passed=True,known_phase_shift_invariant=True,large_state_offset_rejected=True,contact_identity_verified=True)
