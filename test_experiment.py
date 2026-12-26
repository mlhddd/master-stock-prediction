import unittest
import torch
from experiment import fit, folds, ic, ranks, simulate

torch.set_num_threads(1)


class ExperimentTests(unittest.TestCase):
    def test_temporal_boundary(self):
        self.assertEqual(len(list(folds(110))), 2)
        splits = list(folds(111))
        self.assertEqual(len(splits), 3)
        seen = set()
        for train, test in splits:
            self.assertLess(max(train) + 1, min(test))
            self.assertTrue(seen.isdisjoint(test))
            seen.update(test)
            self.assertLess(max(test) + 1, 111)

    def test_as_of_membership(self):
        p = simulate()
        x, y = p.sample(54)
        self.assertTrue(torch.equal(y, p.returns[55, :28]))
        p.features[55:] += 500
        p.market[55:] += 500
        p.members[55:] = False
        self.assertTrue(torch.equal(x, p.sample(54)[0]))

    def test_ties_and_ic(self):
        x = torch.tensor([2.0, 3.0, 2.0])
        torch.testing.assert_close(ranks(x), torch.tensor([1.5, 3.0, 1.5]))
        self.assertAlmostEqual(float(ic(x, -x)), -1, places=5)
        self.assertEqual(float(ic(x, x * 0)), 0)

    def test_permutation_equivariance(self):
        p = simulate()
        net = fit(p, range(7, 10), "IC", 5, 1, 17)
        x, _ = p.sample(20)
        order = torch.randperm(len(x))
        torch.testing.assert_close(net(x[order]), net(x)[order], atol=1e-5, rtol=1e-5)
