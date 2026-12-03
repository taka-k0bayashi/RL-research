import unittest

import numpy as np
import torch

from rl_lab.algorithms.risky_progress_network import (
    SharedPolicies, component_parameter_gradients, parameter_dot, parameter_project)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class NetworkLearningTests(unittest.TestCase):
    def test_matching_initialization_and_actual_update(self):
        model = SharedPolicies(2, copies=5)
        before = [p.detach().clone() for p in model.parameters()]
        theta = model()
        np.testing.assert_allclose(theta.detach().cpu(), 0., atol=1e-7)
        for p in model.parameters():
            for copy in range(1, 5):
                torch.testing.assert_close(p[:2], p[2*copy:2*copy+2])
        parameters = list(model.parameters())
        g, e = component_parameter_gradients(theta, [torch.ones_like(theta), -torch.ones_like(theta)], parameters)
        projected = parameter_project(g, e)
        self.assertTrue(bool((parameter_dot(g, projected) >= -1e-5).all()))
        optimizer = torch.optim.SGD(parameters, lr=.1)
        for p, gradient in zip(parameters, g):
            p.grad = -gradient
        optimizer.step()
        self.assertTrue(any(not torch.equal(p, b) for p, b in zip(parameters, before)))
        self.assertEqual(str(next(model.parameters()).device), 'cuda:0')

    def test_parameter_gradient_finite_difference(self):
        model = SharedPolicies(1, copies=1)
        component = torch.tensor([[.2, -.3]], device='cuda')
        gradient = component_parameter_gradients(model(), [component], list(model.parameters()))[0][-1]
        original = model.bo.detach().clone()
        numeric = []
        for j in range(2):
            with torch.no_grad():
                model.bo.copy_(original); model.bo[0, j] += .001
                plus = float((model()*component).sum())
                model.bo.copy_(original); model.bo[0, j] -= .001
                minus = float((model()*component).sum())
                numeric.append((plus-minus)/.002)
        np.testing.assert_allclose(gradient.detach().cpu()[0], numeric, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
