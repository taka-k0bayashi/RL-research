"""Frozen L0-L4 design; guards are operational tests, not safety guarantees."""
METHODS=['L0','L1','L2','L3','L4']
CASES={
    'flat':(0.,0.,0.),'rough1':(.01,0.,0.),'rough2':(.02,0.,0.),
    'rough3':(.03,0.,0.),'rough5':(.05,0.,0.),
    'forward06':(0.,.6,4.5),'backward06':(0.,-.6,5.5),
    'forward09':(0.,.9,5.),'backward09':(0.,-.9,5.)}
PROTECT={'L0':[],'L1':[],'L2':['flat'],'L3':['flat','rough1','rough3'],
    'L4':['flat','rough1','rough3','forward06','backward06']}
REFERENCE_CASES=PROTECT['L4']
AUDIT_CASES=['flat','rough1','rough2','rough3','rough5','forward09','backward09']
UPDATES=128
BLOCK=16
EPISODES=16
BUDGET=320000
GOAL_DROP=.05
FALL_INCREASE=.10
UNCERTAINTY=1.
SHRINK=.5
RECOVER=1.1
MIN_CONFIDENCE=.03125


def panel_seed(seed,block=0,kind='selection'):
    return {'selection':310000000,'qualification':510000000,'audit':610000000}[kind]+seed*100000+block*1000
