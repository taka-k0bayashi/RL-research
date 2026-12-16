import unittest
from studies.reward_design.locomotion2d.protection_ablation.run_experiment import mode,select_budget


class ProtectionAblationTest(unittest.TestCase):
    def test_two_caps_and_rejection_are_separate_factors(self):
        self.assertEqual(mode('G2'),dict(maximum=.3,margin=True,reject=False))
        self.assertEqual(mode('G3'),dict(maximum=.3,margin=True,reject=True))
        self.assertEqual(mode('G4'),dict(maximum=1.,margin=True,reject=False))
        self.assertEqual(mode('G5'),dict(maximum=1.,margin=True,reject=True))
        self.assertFalse(mode('G0')['margin']);self.assertFalse(mode('G1')['reject'])

    def test_budget_is_cost_based_and_never_looks_at_performance(self):
        rows=[dict(update=0,total_steps=8000,success=0.),dict(update=8,total_steps=60000,success=0.),
              dict(update=16,total_steps=100000,success=1.),dict(update=24,total_steps=140000,success=0.)]
        self.assertEqual(select_budget(rows,140000)['update'],24)
        self.assertEqual(select_budget(rows,139999)['update'],16)
        with self.assertRaises(ValueError):select_budget(rows,7999)


if __name__=='__main__':unittest.main()
