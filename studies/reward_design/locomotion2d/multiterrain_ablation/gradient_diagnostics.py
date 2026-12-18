"""Two independent frozen-source banks; nested MC estimates, no iterative learning."""
import json,time
from pathlib import Path
import numpy as np
import torch
from .learner import create,snapshot,load,full_equal
from studies.reward_design.locomotion2d.protected_directions.sample import sample
from studies.reward_design.locomotion2d.protected_directions import direction
from studies.reward_design.locomotion2d.protected_directions.settings import PROTECTED,REFERENCE_ROOT
from studies.reward_design.locomotion2d.robust_efficiency.evaluate import evaluate
from studies.reward_design.locomotion2d.terrain_energy.run_experiment import ROOT,sha
from .analyze import write_csv


def cosine(a,b):
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denominator) if denominator>1e-12 else None


def gradient(scores,values,n):
    y=np.asarray(values[:n],dtype=float);adv=y-(y.sum()-y)/(n-1)
    return adv@scores[:n]/n


def measure(seed,out,episodes=256):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    p,opt,cfg,parent=create(seed);anchor=snapshot(p,opt);banks={};steps=0;estimates={};independent=[];within=[];score_files=[]
    sizes=[n for n in [16,64,256] if n<=episodes]
    assert sizes and episodes in sizes
    for panel_id in [0,1]:
        bank={}
        for case in PROTECTED:
            folder=out/f'panel{panel_id}'/case
            result=sample(p,cfg,910000000+panel_id*100000000+seed*100000,case,folder,episodes)
            traces=[];scores=[]
            for i in range(episodes):
                with np.load(folder/f'episode{i}.npz') as data:trace={k:data[k] for k in data.files}
                traces.append(trace)
                obs=torch.tensor(trace['raw_obs'],device='cuda',dtype=torch.float32)
                action=torch.tensor(trace['action'],device='cuda',dtype=torch.float32)
                logp=p.distribution(p.normalize(obs)).log_prob(action).double().sum()
                score=direction.flatten(torch.autograd.grad(logp,direction.actor_parameters(p))).detach().cpu().numpy()
                assert np.isfinite(score).all();scores.append(score)
            scores=np.asarray(scores,dtype=np.float64)
            np.savez_compressed(folder/'scores.npz',scores=scores)
            score_files.append(dict(path=str((folder/'scores.npz').relative_to(ROOT)),sha256=sha(folder/'scores.npz')))
            bank[case]=(result,traces);steps+=result['physical_steps']
            values=dict(goal=[r['goal_fraction'] for r in result['rows']],fall=[float(r['fall']) for r in result['rows']],work=[r['work'] for r in result['rows']])
            for n in sizes:
                for metric,returns in values.items():
                    g=gradient(scores,returns,n);estimates[panel_id,case,n,metric]=g
                    within.append(dict(seed=seed,panel=panel_id,case=case,n=n,metric=metric,norm=float(np.linalg.norm(g)),
                        zero_gradient=bool(np.linalg.norm(g)<1e-12),observed_falls=int(sum(values['fall'][:n]))))
        banks[panel_id]=bank
    for case in PROTECTED:
        for n in sizes:
            for metric in ['goal','fall','work']:
                a=estimates[0,case,n,metric];b=estimates[1,case,n,metric]
                independent.append(dict(seed=seed,case=case,n=n,metric=metric,cosine=cosine(a,b),
                    norm0=float(np.linalg.norm(a)),norm1=float(np.linalg.norm(b))))
    interactions=[]
    for panel_id in [0,1]:
        for n in sizes:
            for case in PROTECTED:
                for label,b in [('flat_goal',estimates[panel_id,'flat',n,'goal']),('flat_work',estimates[panel_id,'flat',n,'work'])]:
                    a=estimates[panel_id,case,n,'goal']
                    interactions.append(dict(seed=seed,panel=panel_id,n=n,case=case,other=label,dot=float(a@b),cosine=cosine(a,b)))
    # Hold gradient samples (16 episodes) fixed and vary only damping for proposals.
    sources={};refs={};samples={};predictions=[]
    for case in PROTECTED:
        r,t=banks[0][case];rows=r['rows'][:16]
        small=dict(r,rows=rows,goal_fraction=float(np.mean([x['goal_fraction'] for x in rows])),fall=float(np.mean([x['fall'] for x in rows])))
        samples[case]=(small,t[:16])
        refs[case]=json.loads((ROOT/REFERENCE_ROOT/f'seed{seed}/block1'/case/'result.json').read_text())
        folder=out/'paired_baseline'/case
        sources[case]=evaluate(p,cfg,1110000000+seed*100000,case,folder,16);steps+=sources[case]['physical_steps']
    damping_original=direction.FISHER_DAMPING
    proposal_records=[]
    try:
        for damping in [.01,.1,1.]:
            load(p,opt,anchor);direction.FISHER_DAMPING=damping
            before=direction.flatten(direction.actor_parameters(p)).detach().clone()
            info=direction.propose(p,samples,refs)
            delta=(direction.flatten(direction.actor_parameters(p)).detach()-before).cpu().numpy().astype(float)
            proposal_records.append(dict(info,damping=damping))
            for case in PROTECTED:
                result=evaluate(p,cfg,1110000000+seed*100000,case,out/f'damping{damping}'/case,16)
                steps+=result['physical_steps'];baseline=sources[case]
                for metric in ['goal','fall','work']:
                    observed=(result['goal_fraction']-baseline['goal_fraction'] if metric=='goal' else
                              result['fall']-baseline['fall'] if metric=='fall' else
                              np.mean([r['work'] for r in result['rows']])-np.mean([r['work'] for r in baseline['rows']]))
                    predictions.append(dict(seed=seed,damping=damping,case=case,metric=metric,
                        predicted=float(estimates[0,case,16,metric]@delta),observed=float(observed),
                        actual_kl=info['actual_kl'],status=info['status']))
    finally:
        direction.FISHER_DAMPING=damping_original;load(p,opt,anchor)
    assert full_equal(anchor,snapshot(p,opt))
    result=dict(passed=True,seed=seed,source=str(parent.relative_to(ROOT)),source_sha256=sha(parent),
        episodes_per_panel_case=episodes,independent_panels=2,sizes=sizes,physical_steps=steps,
        actual_device='cuda:0',allocated_bytes=torch.cuda.memory_allocated(),frozen_source_restored=True,
        independent=independent,within=within,interactions=interactions,predictions=predictions,proposals=proposal_records,score_files=score_files,
        seconds=time.perf_counter()-started,limitations='Three reused exploratory seeds; nested prefixes are not independent; probe candidates are not iterative learning')
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


def aggregate(raw,out,seeds=(100,103,106)):
    raw=Path(raw);out=Path(out);out.mkdir(parents=True,exist_ok=True);results=[];verified_episodes=0
    for seed in seeds:
        folder=raw/f'seed{seed}';r=json.loads((folder/'result.json').read_text());assert r['passed'] and r['sizes']==[16,64,256]
        for record in r['score_files']:
            path=ROOT/record['path'];assert sha(path)==record['sha256']
            case=path.parent.name;panel=int(path.parent.parent.name.removeprefix('panel'))
            ev=json.loads((path.parent/'result.json').read_text())
            with np.load(path) as data:scores=data['scores']
            assert scores.shape[0]==256 and np.isfinite(scores).all()
            for n in [16,64,256]:
                for metric in ['goal','fall','work']:
                    values=[row['goal_fraction' if metric=='goal' else metric] for row in ev['rows']]
                    g=gradient(scores,values,n)
                    expected=next(x for x in r['within'] if x['panel']==panel and x['case']==case and x['n']==n and x['metric']==metric)
                    assert abs(float(np.linalg.norm(g))-expected['norm'])<1e-8
        count=0
        for file in folder.rglob('result.json'):
            if file.parent==folder:continue
            ev=json.loads(file.read_text());count+=ev['physical_steps']
            for name,digest in ev['traces'].items():
                assert sha(file.parent/name)==digest
                with np.load(file.parent/name) as a:
                    assert np.isfinite(a['features']).all() and len(a['features'])>0
                verified_episodes+=1
        assert count==r['physical_steps'];results.append(r)
    for key in ['independent','within','interactions','predictions']:
        write_csv(out/f'gradient_{key}.csv',[v for r in results for v in r[key]])
    summary=[]
    for case in PROTECTED:
        for n in [16,64,256]:
            for metric in ['goal','fall','work']:
                pairs=[v for r in results for v in r['independent'] if v['case']==case and v['n']==n and v['metric']==metric]
                values=[v['cosine'] for v in pairs if v['cosine'] is not None]
                cells=[v for r in results for v in r['within'] if v['case']==case and v['n']==n and v['metric']==metric]
                summary.append(dict(case=case,n=n,metric=metric,mean_independent_cosine=float(np.mean(values)) if values else None,
                    defined_seed_pairs=len(values),undefined_seed_pairs=len(pairs)-len(values),zero_gradients=sum(v['zero_gradient'] for v in cells),
                    panels_total=len(cells)))
    write_csv(out/'gradient_summary.csv',summary)
    proof=dict(passed=True,seeds=list(seeds),panels=2,episodes_per_case_panel=256,verified_episodes=verified_episodes,
        physical_steps=sum(r['physical_steps'] for r in results),actual_device='cuda:0',source_states_restored=True)
    (out/'gradient_verification.json').write_text(json.dumps(proof,indent=2))
    text=['# 凍結H0上のM5勾配診断','',
        '既存seed100・103・106、独立2パネル、各地形256エピソード。16・64・256は各銀行の入れ子prefixであり、独立反復ではない。',
        '候補の反復学習は行わず、同一16軌跡の勾配から減衰0.01・0.1・1.0の単発更新を生成し、別パネルで予測差と実測差を比較した。',
        'withinはゼロ転倒勾配と観測転倒数、independentはパネル間cos、interactionsは地形間・目的仕事のdot/cos、predictionsは一次予測と独立実測差。',
        '転倒が観測されず勾配が0でも母集団の勾配0を意味しない。実機電力・一般的な自然勾配の優位性の検証ではない。']
    text+=['','|地形|軌跡数|勾配|独立パネルcos平均|定義できたseed数|ゼロ勾配パネル数/6|',
           '|---|---:|---|---:|---:|---:|']
    for row in summary:
        value='未定義' if row['mean_independent_cosine'] is None else f"{row['mean_independent_cosine']:.3f}"
        text.append(f"|{row['case']}|{row['n']}|{row['metric']}|{value}|{row['defined_seed_pairs']}|{row['zero_gradients']}/6|")
    (out/'GRADIENT_RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8');return proof
