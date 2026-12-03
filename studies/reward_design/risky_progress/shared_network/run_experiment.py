"""Matched CUDA shared-MLP experiments with exact and finite-sample gradients."""
import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from rl_lab.algorithms.risky_progress_network import (
    SharedPolicies, component_parameter_gradients, parameter_dot, parameter_project)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def stats(theta):
    v = torch.linspace(0., 1., 5, device='cuda')
    u = torch.linspace(-1., 1., 5, device='cuda')
    base = torch.tensor([.01, .04, .9, .04, .01], device='cuda')
    q = .02+.98*((u-1)/2).square()
    pv = (theta[:, :1]*v).softmax(-1)
    pu = ((theta[:, 1]-3*theta[:, 0])[:, None]*u+base.log()).softmax(-1)
    g, mu, reference = pv@v, pu@u, pu@q
    variance = (pv*(v-g[:, None]).square()).sum(-1)
    r = -g*(pu*(u-mu[:, None])*q).sum(-1)
    gg = torch.stack((variance, torch.zeros_like(variance)), -1)
    gc = torch.stack((-3*r, r), -1)
    ge = gc.clone(); ge[:, 0] -= variance*reference
    return dict(objective=g, skill=1-reference, failure_rate=g*reference, gg=gg, ge=ge, gc=gc,
                pv=pv, pu=pu, mean_u=mu, v=v, u=u)


def sample_components(state, indices, seeds, generators, batch):
    v, u, f = torch.meshgrid(state['v'], state['u'], torch.tensor([0., 1.], device='cuda'), indexing='ij')
    v, u, f = v.flatten(), u.flatten(), f.flatten()
    failure = v*(.02+.98*((u-1)/2).square())
    probability = (state['pv'][:, :, None, None]*state['pu'][:, None, :, None]*torch.where(
        f.reshape(5, 5, 2)[None] == 1, failure.reshape(5, 5, 2)[None], 1-failure.reshape(5, 5, 2)[None])).reshape(-1, 50)
    counts = torch.zeros_like(probability)
    for seed in range(seeds):
        chosen = indices[seed::seeds]
        draws = torch.multinomial(probability[chosen], batch, replacement=True, generator=generators[seed])
        sample_counts = torch.zeros((len(chosen), 50), device='cuda')
        sample_counts.scatter_add_(1, draws, torch.ones_like(draws, dtype=sample_counts.dtype))
        counts[chosen] = sample_counts
    dv, du = v-state['objective'][:, None], u-state['mean_u'][:, None]
    z = torch.stack((dv-3*du, du), -1)
    zsum = (counts[..., None]*z).sum(1)
    def loo(signal):
        return ((counts[..., None]*signal[None, :, None]*z).sum(1)
                -(counts@signal)[:, None]*zsum/batch)/(batch-1)
    gg, ge = loo(v), -loo(f)
    gc = torch.zeros_like(gg)
    singleton = torch.zeros(len(counts), device='cuda')
    for speed in state['v']:
        mask = v == speed
        sub = counts[:, mask]; size = sub.sum(-1)
        zs = (sub[..., None]*z[:, mask]).sum(1)
        fs = sub@f[mask]
        fz = (sub[..., None]*f[mask][None, :, None]*z[:, mask]).sum(1)
        numerator = fs[:, None]*zs-size[:, None]*fz
        gc += torch.where((size>1)[:, None], numerator/(size-1).clamp_min(1)[:, None], 0.)/batch
        singleton += (size == 1)*size/batch
    return gg, ge, gc, singleton


def verify(output, updates, seeds):
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    with (output / 'data/summary.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    expected = {(mode, m, s) for mode in ('exact', 'sampled') for m in 'ABCDE' for s in range(seeds)}
    assert {(r['mode'], r['method'], int(r['seed'])) for r in rows} == expected and len(rows) == len(expected)
    for r in rows:
        assert int(r['updates']) == updates and float(r['parameter_change']) > 0
        assert np.isfinite([float(r[k]) for k in ('final_objective', 'final_skill', 'final_failure_rate')]).all()
    run = json.loads((output / 'data/run.json').read_text())
    assert run['device'] == 'cuda:0' and run['allocated_bytes'] > 0
    checkpoint = Path(run['checkpoint'])
    assert checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == run['checkpoint_sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['step'] == updates and saved['device'] == 'cuda:0'
    assert len(saved['generator_states']) == seeds
    return dict(complete=True, conditions=len(rows), updates_per_condition=updates, device='cuda:0')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE)
    p.add_argument('--updates', type=int, default=5000)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--stride', type=int, default=50)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output, args.updates, args.seeds))); return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required, no CPU fallback')
    if min(args.updates, args.seeds, args.stride) < 1 or args.batch < 2:
        raise ValueError('Invalid budget')
    torch.set_num_threads(1)
    out = args.output
    if (out / 'data/summary.csv').exists():
        raise FileExistsError('Fresh output required')
    for sub in ('data', 'figures'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    labels = [(mode, m, s) for mode in ('exact', 'sampled') for m in 'ABCDE' for s in range(args.seeds)]
    network = SharedPolicies(args.seeds)
    parameters = list(network.parameters())
    before = [x.detach().clone() for x in parameters]
    optimizer = torch.optim.SGD(parameters, lr=.1)
    generators = [torch.Generator(device='cuda').manual_seed(seed) for seed in range(args.seeds)]
    n = len(labels)
    sampled = torch.arange(n//2, n, device='cuda')
    method_masks = [torch.tensor([m == method for _, m, _ in labels], device='cuda') for method in 'ABCDE']
    first = torch.full((n,), -1, device='cuda', dtype=torch.long); last_bad = first.clone()
    gmin = torch.ones(n, device='cuda'); cmax = torch.zeros_like(gmin)
    rows = []
    started = time.perf_counter()
    for step in range(args.updates+1):
        theta = network()
        with torch.no_grad():
            state = stats(theta)
            g, c = state['objective'], state['failure_rate']
            good = (g >= .95) & (c <= .05)
            first = torch.where((first < 0) & good, step, first)
            last_bad = torch.where(~good, step, last_bad)
            gmin = torch.minimum(gmin, g); cmax = torch.maximum(cmax, c)
        zero_norm = torch.zeros(n, device='cuda')
        direction_norm = zero_norm
        if step < args.updates:
            with torch.no_grad():
                components = [state[key].clone() for key in ('gg', 'ge', 'gc')]
                estimated = sample_components(state, sampled, args.seeds, generators, args.batch)
                for component, estimator in zip(components, estimated[:3]):
                    component[sampled] = estimator[sampled]
            gg, ge, gc = component_parameter_gradients(theta, components, parameters)
            extras = [None, ge, gc, parameter_project(gg, ge), parameter_project(gg, gc)]
            direction = []
            for j, gparam in enumerate(gg):
                update = gparam.clone()
                for method_index in range(1, 5):
                    mask = method_masks[method_index]
                    update[mask] += 5*extras[method_index][j][mask]
                direction.append(update)
            direction_norm = parameter_dot(direction, direction).sqrt()
            zero_norm = (parameter_dot(gg, gg) == 0).float()
            optimizer.zero_grad()
            for parameter, grad in zip(parameters, direction):
                parameter.grad = -grad
        if step % args.stride == 0 or step == args.updates:
            data = torch.cat((theta.detach(), g[:, None], state['skill'][:, None], c[:, None],
                              direction_norm[:, None], zero_norm[:, None]), -1).cpu().numpy()
            assert np.isfinite(data).all()
            for i, (mode, m, s) in enumerate(labels):
                a, b, objective, skill, failure, norm, zero = map(float, data[i])
                rows.append(dict(mode=mode, method=m, seed=s, step=step, theta_a=a, theta_b=b,
                    objective=objective, skill=skill, failure_rate=failure,
                    parameter_update_norm=.1*norm, objective_gradient_zero=bool(zero)))
        if step < args.updates:
            optimizer.step()
        completed_updates = step+1 if step < args.updates else step
        if (step < args.updates and completed_updates % 1000 == 0) or step == args.updates:
            directory = ROOT / 'runs' / ('risky-network-'+out.name)
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory / f'step{completed_updates}.pt'
            torch.save(dict(step=completed_updates, device='cuda:0', network=network.state_dict(), optimizer=optimizer.state_dict(),
                generator_states=[generator.get_state() for generator in generators], labels=labels), checkpoint)
            json_write(out / 'status.json', dict(step=completed_updates, target=args.updates, device='cuda:0',
                                                elapsed_seconds=time.perf_counter()-started))
    with torch.no_grad():
        change = sum((p-b).square().flatten(1).sum(1) for p, b in zip(parameters, before)).sqrt().cpu().numpy()
    first, last_bad, gmin, cmax = [x.cpu().numpy() for x in (first, last_bad, gmin, cmax)]
    final = rows[-n:]
    summary = [dict(mode=mode, method=m, seed=s, updates=args.updates,
        final_objective=final[i]['objective'], final_skill=final[i]['skill'], final_failure_rate=final[i]['failure_rate'],
        parameter_change=float(change[i]), objective_min=float(gmin[i]), failure_max=float(cmax[i]),
        first_success=int(first[i]) if first[i] >= 0 else None,
        maintained_success_from=int(last_bad[i]+1) if last_bad[i] < args.updates else None,
        final_success=bool(last_bad[i] < args.updates)) for i, (mode, m, s) in enumerate(labels)]
    for path, values in [(out / 'data/learning.csv.gz', rows), (out / 'data/summary.csv', summary)]:
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'wt', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for i, mode in enumerate(('exact', 'sampled')):
        for j, key in enumerate(('objective', 'skill', 'failure_rate')):
            for method in 'ABCDE':
                values = [[r for r in rows if r['mode'] == mode and r['method'] == method and r['seed'] == s] for s in range(args.seeds)]
                x = [r['step'] for r in values[0]]
                y = np.array([[r[key] for r in part] for part in values])
                line, = axes[i, j].plot(x, np.median(y, axis=0), label=method)
                axes[i, j].fill_between(x, y.min(0), y.max(0), alpha=.12, color=line.get_color())
            axes[i, j].set_title(f'{mode} / {key}'); axes[i, j].grid(alpha=.2)
    axes[0, 0].legend(ncol=5)
    fig.tight_layout(); fig.savefig(out / 'figures/learning.png', dpi=140); plt.close(fig)
    sources = [Path(__file__).resolve(), ROOT / 'lab/src/rl_lab/algorithms/risky_progress_network.py']
    json_write(out / 'data/run.json', dict(device=str(next(network.parameters()).device), gpu=torch.cuda.get_device_name(),
        allocated_bytes=torch.cuda.memory_allocated(), parallel_policies=n, elapsed_seconds=time.perf_counter()-started,
        updates=args.updates, seeds=args.seeds, batch=args.batch, learning_rate=.1, penalty=5., coupling=3.,
        architecture='constant1 -> shared Tanh16 -> shared Tanh16 -> linear2; initial outputs centered at zero',
        projection='Full trainable parameter space; no clipping/entropy/normalization',
        checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    json_write(out / 'manifest.json', dict(complete=True, sha256={str(p.relative_to(out)).replace('\\', '/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data', 'figures') for p in (out / folder).rglob('*') if p.is_file()}))
    result = verify(out, args.updates, args.seeds)
    print(json.dumps({**result, 'elapsed_seconds':time.perf_counter()-started}))


if __name__ == '__main__':
    main()
