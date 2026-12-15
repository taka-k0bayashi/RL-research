"""Measure flat-ground feasibility before transferring reward schedules."""
import argparse,json,tomllib,hashlib
from pathlib import Path
from rl_lab.algorithms.locomotion_ppo import run

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs():
    names=['lab/src/rl_lab/algorithms/locomotion_ppo.py','lab/src/rl_lab/envs/box2d_locomotion.py','lab/src/rl_lab/envs/robots2d.py',
           'lab/src/rl_lab/envs/__init__.py','lab/tests/test_locomotion_ppo.py','lab/tests/test_locomotion2d.py']
    return {p:sha(ROOT/p) for p in names}|{p.relative_to(ROOT).as_posix():sha(p) for p in HERE.glob('*') if p.is_file() and p.suffix in ['.py','.toml']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['composite','goal_only'],required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--trial',action='store_true');a=p.parse_args()
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    if a.trial:cfg.update(updates=4,rollout_steps=64,episode_seconds=1.,checkpoint_interval=4,evaluation_episodes=2,final_evaluation_episodes=2)
    record=run(cfg,a.method,a.seed,a.output)
    (a.output/'inputs.json').write_text(json.dumps(inputs(),indent=2))
    (a.output/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in a.output.iterdir() if p.is_file()},indent=2))
    print(json.dumps(dict(method=a.method,seed=a.seed,actual_device=record['actual_device'],executed_steps=record['executed_steps'],seconds=record['seconds'])))


if __name__=='__main__':main()
