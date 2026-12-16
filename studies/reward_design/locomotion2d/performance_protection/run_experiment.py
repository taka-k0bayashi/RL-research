import argparse, json, random, time, tomllib
from pathlib import Path
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.efficiency_transfer.run_experiment import inputs as inherited_inputs, sha
from .learner import coefficients, stream, snapshot, load, feasible, margin_weight, dual_step

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT/'runs/locomotion2d-performance-protection'


def rules():
    return tomllib.loads((HERE/'config.toml').read_text())


def configured(method):
    cfg = tomllib.loads((ROOT/'studies/reward_design/locomotion2d/flat_ground/config.toml').read_text())
    cfg.update(updates=384 if method == 'E5' else 128, checkpoint_interval=32)
    return cfg


def source(method, seed):
    old = ROOT/'runs/locomotion2d-efficiency/paths'
    if method.startswith('F'): return old/f'D0-seed{seed}/step128.pt'
    if method in ['E2', 'E3']: return old/f'C3-seed{seed}/step256.pt'
    if method == 'E4': return old/f'C4-seed{seed}/step256.pt'
    return None


def inputs():
    values = inherited_inputs()
    for file in [*HERE.glob('*.py'), HERE/'config.toml', ROOT/'lab/tests/test_locomotion_performance_protection.py']:
        values[file.relative_to(ROOT).as_posix()] = sha(file)
    return values


def qualify(seed, out, episodes=128):
    torch.set_num_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    file = source('F0', seed); saved = torch.load(file, weights_only=True, map_location='cpu')
    p = base.Policy(30, 8).cuda(); p.load_state_dict(saved['policy'])
    result = base.evaluate(p, configured('F0'), 101000000+seed*1000, episodes, 1.)
    eligible = result['success'] >= .95 and result['fall_rate'] <= .05
    proof = dict(seed=seed, checkpoint=str(file.relative_to(ROOT)), sha256=sha(file),
                 actual_device=str(next(p.parameters()).device), allocated_bytes=torch.cuda.memory_allocated(),
                 eligible=eligible, evaluation=result, dense_floor=.95*result['goal_fraction'])
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(proof, indent=2))
    return proof


def train(method, seed, out, trial=False):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    cfg = configured(method); settings = rules()
    if trial: cfg.update(updates=4, rollout_steps=64, checkpoint_interval=4, evaluation_episodes=2, final_evaluation_episodes=2)
    interval = 2 if trial else settings['selection_interval']
    selection_n = 2 if trial else settings['selection_episodes']
    p = base.Policy(30, 8).cuda(); optimizer = torch.optim.Adam(p.parameters(), lr=cfg['learning_rate'], eps=1e-5)
    controls = list(coefficients(method)); parent = source(method, seed)
    offset = 200 if method.startswith('F') else (100 if parent else 0)
    collector = stream(p, cfg, seed+offset, controls)
    if parent: load(p, optimizer, torch.load(parent, weights_only=True, map_location='cpu'))
    qualification = json.loads((RAW/'qualification'/f'seed{seed}.json').read_text()) if method.startswith('F') else None
    if qualification and not qualification['eligible']: raise RuntimeError('F source failed preregistered qualification')
    floor = qualification['dense_floor'] if qualification else None
    out = Path(out); out.mkdir(parents=True, exist_ok=False); start = time.perf_counter()
    diagnostics = []; evaluations = []; decisions = []; reset_log = []
    prefix = 786432 if method.startswith('F') else (524288 if parent else 0)
    def save(step):
        torch.save(dict(**snapshot(p, optimizer), config=cfg, method=method, seed=seed, updates=step,
                        executed_steps=collector.steps, controls=list(controls), resume_supported=False), out/f'step{step}.pt')
    def audit(step, n):
        for noise in [0., 1.]:
            evaluations.append(dict(update=step, noise=noise, **base.evaluate(p, cfg, 30000000+seed, n, noise)))
    startup = dict(actual_device=str(next(p.parameters()).device), allocated_bytes=torch.cuda.memory_allocated(),
                   environments=len(collector.envs), initial_controls=list(controls), source=str(parent.relative_to(ROOT)) if parent else None,
                   source_sha256=sha(parent) if parent else None, environment_reset_seed=seed+offset,
                   normalizer_reinitialized=not bool(parent), optimizer_state_count=len(optimizer.state), exact_physics_resume=False)
    (out/'startup.json').write_text(json.dumps(startup, indent=2)); save(0); audit(0, cfg['evaluation_episodes'])
    anchor = snapshot(p, optimizer); retained = qualification['evaluation'] if qualification else None
    try:
        for step in range(1, cfg['updates']+1):
            if method == 'F5' and (step-1) % interval == 0:
                controls[1] = margin_weight(retained['goal_fraction'], qualification['evaluation']['goal_fraction'], floor)
            used = list(controls); data, info = collector.collect('composite'); t = time.perf_counter()
            stats = base.update(p, optimizer, data, cfg); p.observe(data['raw_obs'])
            diagnostics.append(dict(update=step, total_steps=collector.steps, controls=used, update_seconds=time.perf_counter()-t, **info, **stats))
            if method in ['F4', 'F5'] and step % interval == 0:
                ev = base.evaluate(p, cfg, 102000000+seed*10000+step*100, selection_n, 1.)
                accepted = method != 'F5' or feasible(ev, floor, settings)
                decisions.append(dict(update=step, selection_seed=102000000+seed*10000+step*100, candidate=ev,
                                      accepted=accepted, controls=list(controls), dense_floor=floor))
                if method == 'F4':
                    controls[0], controls[2] = dual_step(controls[0], controls[2], ev, floor, settings)
                if method == 'F5':
                    if accepted:
                        anchor = snapshot(p, optimizer); retained = ev
                    else:
                        steps, episodes, serial = collector.steps, collector.episodes, collector.serial
                        discarded = sum(a['steps'] > 0 for a in collector.acc)
                        collector.close()
                        collector = stream(p, cfg, seed+offset+1000*step, controls)
                        load(p, optimizer, anchor)
                        collector.steps = steps; collector.episodes = episodes; collector.serial = serial
                        reset_log.append(dict(update=step, seed=seed+offset+1000*step, discarded_partial_episodes=discarded,
                                              reason='Rejected block; restore learner and reset unsaved Box2D worlds'))
                    torch.save(snapshot(p, optimizer), out/f'block{step}.pt')
            if step % cfg['checkpoint_interval'] == 0 or step == cfg['updates']:
                save(step); audit(step, cfg['final_evaluation_episodes'] if step == cfg['updates'] else cfg['evaluation_episodes'])
            (out/'progress.json').write_text(json.dumps(dict(update=step, updates=cfg['updates'], executed_steps=collector.steps,
                                                           seconds=time.perf_counter()-start, last_update=diagnostics[-1])))
    finally: collector.close()
    result = dict(config=cfg, method=method, seed=seed, seconds=time.perf_counter()-start, actual_device='cuda:0',
                  executed_steps=collector.steps, shared_prefix_steps=prefix, diagnostics=diagnostics, evaluations=evaluations,
                  audit_steps=sum(a['executed_steps'] for a in evaluations), decisions=decisions, reset_log=reset_log,
                  selection_steps=sum(d['candidate']['executed_steps'] for d in decisions), training_episodes=collector.episodes,
                  qualification=qualification)
    (out/'result.json').write_text(json.dumps(result, indent=2)); (out/'inputs.json').write_text(json.dumps(inputs(), indent=2))
    (out/'manifest.json').write_text(json.dumps({f.name:sha(f) for f in out.iterdir() if f.is_file()}, indent=2))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('--method'); cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--output', type=Path, required=True); cli.add_argument('--trial', action='store_true'); cli.add_argument('--qualify', action='store_true')
    args = cli.parse_args()
    r = qualify(args.seed, args.output) if args.qualify else train(args.method, args.seed, args.output, args.trial)
    print(json.dumps(dict(eligible=r.get('eligible'), method=r.get('method'), seconds=r.get('seconds'))))
