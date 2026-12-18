import json,time
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from .environment import QualityA2
from .metrics import saved_metrics,quality_metrics
from studies.reward_design.locomotion2d.gait_diagnostics.measure import original_features
from studies.reward_design.locomotion2d.signal_validation.diagnostics import read
from studies.reward_design.locomotion2d.n_confirmation.source import create
from studies.reward_design.locomotion2d.protected_directions.learner import load,snapshot,full_equal
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from studies.reward_design.locomotion2d.adaptive_experience.paths import canonical_path

METHODS=['H0','P0','P1','P2','P3','P4']
CONDITIONS={
 'noise100':(1.,0,0.),'noise50':(.5,0,0.),'noise25':(.25,0,0.),'noise0':(0.,0,0.),
 'delay20':(0.,1,0.),'delay40':(0.,2,0.),'lag20':(0.,0,.02),'lag50':(0.,0,.05)}


def mapping(method,seed):
    if method=='H0':path=ROOT/'runs/locomotion2d-n-confirmation/main/source_audits'/f'seed{seed}'/'audit_map.json'
    elif method=='P0':path=ROOT/'runs/locomotion2d-n-confirmation/main/paths'/f'N1-seed{seed}'/'audit_map.json'
    elif method in ['P1','P2']:path=ROOT/'runs/locomotion2d-adaptive-experience/main/paths'/f'{method}-seed{seed}'/'audit_map.json'
    elif method=='P3':path=ROOT/'runs/locomotion2d-signal-validation/main/fixed/paths'/f'P3-seed{seed}'/'audit_map.json'
    else:path=ROOT/'runs/locomotion2d-likelihood-updates/main/fixed/paths'/f'P4-seed{seed}'/'audit_map.json'
    return path,read(path)


def policy(method,seed):
    p,opt,cfg,_,_=create(seed,ROOT/'runs/locomotion2d-n-confirmation/main/sources'/f'seed{seed}')
    path,meta=mapping(method,seed);entry=next(x for x in meta['audits'] if x['case']=='flat')
    checkpoint=ROOT/entry['checkpoint'];assert sha(checkpoint)==entry['checkpoint_sha256']
    load(p,opt,torch.load(checkpoint,weights_only=True,map_location='cpu'))
    return p,opt,cfg,checkpoint


def analyze_saved(method,seed,out):
    path,meta=mapping(method,seed);rows=[];hashes={str(path.relative_to(ROOT)):sha(path)}
    for case in ['flat','rough3']:
        record=next(x for x in meta['audits'] if x['case']==case);file=ROOT/record['result']
        assert sha(file)==record['sha256'];ev=read(file);hashes[record['result']]=sha(file)
        for i in range(16):
            trace=file.parent/f'episode{i}.npz';assert sha(trace)==ev['traces'][trace.name]
            hashes[str(trace.relative_to(ROOT))]=sha(trace)
            with np.load(trace) as data:metrics=saved_metrics(data['action'],data['features'])
            row=ev['rows'][i]
            rows.append(dict(method=method,seed=seed,case=case,episode=i,success=row['success'],fall=row['fall'],length=row['length'],**metrics))
    record=dict(passed=True,rows=rows,inputs=hashes,new_physical_steps=0)
    out=canonical_path(out);out.mkdir(parents=True,exist_ok=False);(out/'result.json').write_text(json.dumps(record,indent=2))
    return record


def evaluate(p,cfg,seed,case,condition,out,episodes=8):
    out=canonical_path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    scale,delay,tau=CONDITIONS[condition];panel=1610000000+seed*100000
    generator=torch.Generator(device='cuda').manual_seed(panel+50000000)
    epsilon=torch.randn((episodes,500,8),device='cuda',generator=generator)
    envs=[QualityA2(base.options(cfg),0. if case=='flat' else .03,delay,tau) for _ in range(episodes)]
    obs=np.stack([e.reset(panel+i) for i,e in enumerate(envs)]);active=np.ones(episodes,dtype=bool)
    keys=['features','ends','action','mean','noise','applied_action','raw_obs','contacts','normal','tangent','footx','slip','body','angular_velocity','q','qd','qd_before','torque','torque_command']
    arrays=[{k:[] for k in keys} for _ in envs]
    try:
        for step in range(500):
            ids=np.flatnonzero(active)
            if not len(ids):break
            raw=obs[ids].copy()
            with torch.no_grad():
                dist=p.distribution(p.normalize(torch.as_tensor(raw,device='cuda')))
                actions=dist.loc+scale*dist.scale*epsilon[torch.as_tensor(ids,device='cuda'),step]
            for i,observation,action,mean in zip(ids,raw,actions.cpu().numpy(),dist.loc.cpu().numpy()):
                obs[i],_,term,trunc,info=envs[i].step_detailed(action);data=arrays[i]
                data['features'].append(original_features(info));data['ends'].append([term,trunc]);data['action'].append(action.copy())
                data['mean'].append(mean.copy());data['noise'].append(action-mean);data['raw_obs'].append(observation)
                data['applied_action'].append(envs[i].applied_action.copy())
                for key in keys[7:]:data[key].append(np.asarray([x[key] for x in envs[i].quality]))
                if term or trunc:active[i]=False
    finally:
        for env in envs:env.close()
    rows=[];traces={};std=p.distribution(p.normalize(torch.zeros((1,30),device='cuda'))).scale[0].detach().cpu().numpy()
    for i,array in enumerate(arrays):
        data={k:np.asarray(v) for k,v in array.items()};features=data['features'];length=len(features)
        assert all(np.isfinite(v).all() for v in data.values())
        rmse=float(np.sqrt(features[:,10].mean()));fall=bool(data['ends'][-1,0])
        row=dict(episode=i,length=length,success=bool(not fall and length==500 and features[-1,8]>=5 and rmse<=.5),
            fall=fall,distance=float(features[-1,8]),world_rmse=float(np.sqrt(features[:,11].mean())),goal=float(features[:,9].sum()/10),
            work=float(features[:,1].sum()),torque_square=float(features[:,0].sum()),
            expected_noise_difference=float(2*scale**2*np.sum(std**2)),expected_noise_rate=float(2*scale**2*np.sum(std**2)/.02**2),
            **quality_metrics(data))
        file=out/f'episode{i}.npz';np.savez_compressed(file,**data);traces[file.name]=sha(file);rows.append(row)
    result=dict(passed=True,case=case,condition=condition,noise_scale=scale,delay_steps=delay,tau_seconds=tau,
        panel=panel,episodes=episodes,rows=rows,traces=traces,terrain_sha256=[e.terrain_sha256 for e in envs],
        physical_steps=sum(x['length'] for x in rows),actual_device=str(next(p.parameters()).device),
        allocated_bytes=torch.cuda.memory_allocated(),seconds=time.perf_counter()-started,
        velocity_limit=envs[0]._velocity_limit.tolist(),effort=envs[0]._effort.tolist())
    (out/'result.json').write_text(json.dumps(result,indent=2));return result


def job(method,seed,out,episodes=8,cases=('flat','rough3'),conditions=tuple(CONDITIONS)):
    out=canonical_path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent=policy(method,seed);anchor=snapshot(p,opt)
    saved=analyze_saved(method,seed,out/'saved');evaluations=[]
    for case in cases:
        for condition in conditions:
            folder=out/case/condition;r=evaluate(p,cfg,seed,case,condition,folder,episodes)
            assert full_equal(anchor,snapshot(p,opt))
            evaluations.append(dict(case=case,condition=condition,result=str((folder/'result.json').relative_to(ROOT)),
                sha256=sha(folder/'result.json'),physical_steps=r['physical_steps']))
    result=dict(passed=True,method=method,seed=seed,episodes=episodes,cases=list(cases),conditions=list(conditions),evaluations=evaluations,
        source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),source_states_restored=True,actual_device=str(next(p.parameters()).device),
        new_training_steps=0,physical_steps=sum(x['physical_steps'] for x in evaluations),saved_rows=len(saved['rows']),seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result


def passive_regression(method,seed,out):
    out=canonical_path(out);out.mkdir(parents=True,exist_ok=False)
    p,opt,cfg,parent=policy(method,seed);_,meta=mapping(method,seed);maximum=0.;steps=0
    for case in ['flat','rough3']:
        record=next(x for x in meta['audits'] if x['case']==case);ev=read(ROOT/record['result'])
        trace=(ROOT/record['result']).parent/'episode0.npz';assert sha(trace)==ev['traces'][trace.name]
        env=QualityA2(base.options(cfg),0. if case=='flat' else .03);env.reset(ev['panel'])
        try:
            with np.load(trace) as data:
                for action,expected,end in zip(data['action'],data['features'],data['ends']):
                    _,_,term,trunc,info=env.step_detailed(action);actual=original_features(info)
                    maximum=max(maximum,float(abs(actual-expected).max()))
                    np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-7);assert np.array_equal([term,trunc],end);steps+=1
        finally:env.close()
    result=dict(passed=True,method=method,seed=seed,max_feature_error=maximum,physical_steps=steps)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result
