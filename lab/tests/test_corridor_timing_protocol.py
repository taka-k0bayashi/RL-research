import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from studies.reward_design.risky_corridor.safety_timing import protocol as p
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table


def sample(progress,failure):return dict(progress=progress,failure=failure,failure_count=round(failure*1000),episodes=1000)


class Decisions(unittest.TestCase):
    def test_budget_selection_requires_retention_and_all_seed_constraints(self):
        cohorts={name:[sample(progress,failure)]*5 for name,progress,failure in [('L0',70,.06),('L1',60,.04),('L2',67,.04),('L3',69,.03)]}
        with patch.object(p,'final',side_effect=lambda row:row):
            self.assertEqual(p.select_budget(cohorts)['budget'],256)

    def test_schedule_and_curriculum_selection(self):
        cohorts={f'S{i}':[sample(progress,failure)]*5 for i,(progress,failure) in enumerate([(8,.03),(70,.07),(67,.04),(69,.04),(68,.03),(66,.02)])}
        cohorts.update(D0=[sample(68,.03)]*5,D2=[sample(66,.04)]*5,D3=[sample(60,.03)]*5)
        with patch.object(p,'final',side_effect=lambda row:row):
            self.assertEqual(p.select_timing(cohorts)['pretraining'],60)
            self.assertEqual(p.curriculum_gate(cohorts)['qualifying_methods'],['D2'])

    def test_switch_latching_and_unreached_rule_cost(self):
        data=[]
        for seed in range(5):
            for step in range(0,121,20):
                for kind in ['actual','skill']:
                    data.append(dict(seed=seed,step=step,kind=kind,progress=60 if step>=40 and seed<4 else 0,
                        failure_count=10 if step>=60 and seed<4 else 100,episodes=512,executed_steps=1000))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);table(folder/'decisions.csv',data);result=p.switches(folder)
        lookup={(r['method'],r['seed']):r for r in result}
        self.assertEqual(lookup['D1',0]['pretraining'],40)
        self.assertEqual(lookup['D2',0]['pretraining'],60)
        self.assertEqual(lookup['D3',0]['controller_episodes'],8*512)
        self.assertFalse(lookup['D3',4]['triggered'])
        self.assertEqual(lookup['D3',4]['pretraining'],120)
        self.assertEqual(lookup['D0',0]['controller_episodes'],0)


if __name__=='__main__':unittest.main()
