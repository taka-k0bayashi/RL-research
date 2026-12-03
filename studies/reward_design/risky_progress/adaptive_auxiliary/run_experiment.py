"""Reuse the declared primal-dual implementation for auxiliary comparisons."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('risky_constraint', HERE.parent / 'adaptive_constraint/run_experiment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

if __name__ == '__main__':
    module.main(default_study='auxiliary', default_output=HERE)
