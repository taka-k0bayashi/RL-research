from studies.reward_design.locomotion2d.robust_efficiency.settings import *

METHODS = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5']
PROTECTED = ['flat', 'rough1', 'rough3']
REFERENCE_ROOT = 'runs/locomotion2d-robust-efficiency/main/references'
WORK_COEFFICIENT = .0007924458068710644
FISHER_DAMPING = 1.
TRUST_KL = .005


def proposal_panel(seed, block):
    return 410000000 + seed * 100000 + block * 1000


def audit_panel(seed):
    return 810000000 + seed * 100000
