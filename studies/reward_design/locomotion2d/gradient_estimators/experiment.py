import csv,json,time
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.locomotion2d.multiterrain_ablation.learner import create,snapshot,load,full_equal
from studies.reward_design.locomotion2d.protected_directions.direction import actor_parameters,flatten,assign
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from .estimators import *


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def job(seed,case,out,episodes=128):
    assert episodes in [16,128]
    started=time.perf_counter();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    p,opt,cfg,parent=create(seed);anchor=snapshot(p,opt)
    source=ROOT/'runs/locomotion2d-multiterrain-ablation/main/gradient'/f'seed{seed}'
    old=read(source/'result.json');assert sha(parent)==old['source_sha256']
    hashes={str(parent.relative_to(ROOT)):sha(parent)}
    def trace(panel,index):
        folder=source/f'panel{panel}'/case;file=folder/f'episode{index}.npz'
        if (panel,case) not in manifests:
            meta=read(folder/'result.json');manifests[panel,case]=meta
            hashes[str((folder/'result.json').relative_to(ROOT))]=sha(folder/'result.json')
        assert sha(file)==manifests[panel,case]['traces'][file.name]
        hashes[str(file.relative_to(ROOT))]=sha(file)
        with np.load(file) as a:return {k:a[k] for k in a.files}
    manifests={}
    fitting=[trace(0,i) for i in range(128,256)]
    predict,critic,fit_info=fit(p,fitting,seed+{'flat':0,'rough1':1,'rough3':3}[case])
    torch.save(critic,out/'critic.pt');del fitting
    load(p,opt,anchor)
    dimensions=sum(x.numel() for x in actor_parameters(p));identity_error=0.;fd_error=None
    records=[]
    for panel in [0,1]:
        scores=np.zeros((episodes,dimensions));weighted=np.zeros((episodes,4,3,dimensions));totals=np.zeros((episodes,3))
        for index in range(episodes):
            t=trace(panel,index);r=rewards(t);rtg=returns_to_go(r);totals[index]=r.sum(0)
            row=manifests[panel,case]['rows'][index]
            assert np.allclose(totals[index],[row['goal_fraction'],float(row['fall']),row['work']],rtol=1e-10,atol=1e-9)
            x=inputs(p,t);value=predict(x).cpu().numpy().astype(np.float64)
            advantage=rtg-value;gae1=gae(r,value,1.);gae95=gae(r,value,.95)
            error=float(np.max(abs(advantage-gae1)));identity_error=max(identity_error,error)
            assert error<=1e-8+1e-10*float(abs(rtg).max())
            obs=x[:,:30];actions=torch.tensor(t['action'],dtype=torch.float32,device='cuda')
            params=actor_parameters(p);logp=p.distribution(obs).log_prob(actions).double().sum(-1)
            vectors=[];objectives=[logp.sum()]
            for weights in [rtg,advantage,gae95]:
                for metric in range(3):
                    objectives.append((logp*torch.tensor(weights[:,metric].copy(),device='cuda',dtype=torch.float64)).sum())
            for j,objective in enumerate(objectives):
                gradient=flatten(torch.autograd.grad(objective,params,retain_graph=j<len(objectives)-1)).detach()
                vectors.append(gradient.cpu().numpy().astype(np.float64))
            scores[index]=vectors[0]
            for method,start in [(0,1),(1,4),(3,7)]:weighted[index,method]=np.stack(vectors[start:start+3])
            weighted[index,2]=weighted[index,1] # O2/O3 identical after independent GAE identity check.
            if panel==0 and index==0:
                # Fixed-weight log-likelihood derivative check, not an actor update.
                before=flatten(params).detach().clone();g=torch.tensor(weighted[index,3,0],device='cuda',dtype=torch.float32)
                direction=g/g.norm().clamp_min(1e-12);eps=.001
                def objective_at(sign):
                    assign(params,before+sign*eps*direction)
                    with torch.no_grad():return float((p.distribution(obs).log_prob(actions).double().sum(-1)*torch.tensor(gae95[:,0].copy(),device='cuda')).sum().item())
                plus=objective_at(1);minus=objective_at(-1);assign(params,before)
                exact=float((g@direction).item());fd=(plus-minus)/(2*eps)
                fd_error=abs(fd-exact)/max(abs(exact),1e-5);assert fd_error<.08
            assert np.isfinite(scores[index]).all() and np.isfinite(weighted[index]).all()
        path=out/f'panel{panel}.npz';np.savez_compressed(path,scores=scores,weighted=weighted,totals=totals)
        # O0's per-episode scores must match the historical saved score matrix.
        scorepath=source/f'panel{panel}'/case/'scores.npz'
        record=next(x for x in old['score_files'] if ROOT/x['path']==scorepath)
        assert sha(scorepath)==record['sha256'];hashes[str(scorepath.relative_to(ROOT))]=sha(scorepath)
        with np.load(scorepath) as a:assert np.allclose(scores,a['scores'][:episodes],rtol=1e-6,atol=1e-5)
        records.append(dict(panel=panel,path=str(path.relative_to(ROOT)),sha256=sha(path),episodes=episodes))
    assert full_equal(anchor,snapshot(p,opt))
    result=dict(passed=True,seed=seed,case=case,episodes=episodes,actual_device='cuda:0',fit=fit_info,
        critic=str((out/'critic.pt').relative_to(ROOT)),critic_sha256=sha(out/'critic.pt'),panels=records,
        inputs=hashes,source_actor_optimizer_RNG_unchanged=True,max_O2_O3_weight_error=identity_error,
        directional_finite_difference_relative_error=fd_error,new_physical_steps=0,new_actor_updates=0,
        seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(result,indent=2));return result
