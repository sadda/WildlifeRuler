import unittest

import numpy as np

from wildlife_ruler.methods import TurtleCarapace


class TestFragmentedMasks(unittest.TestCase):
    def test_missing_middle_skips_only_that_measurement(self):
        method = TurtleCarapace(model=None, processor=None)
        mask = np.zeros((2, 50, 180), dtype=bool)
        carapace, head = mask
        head[15:30, 150:170] = True
        carapace[10:40, 10:50] = True
        carapace[10:40, 110:150] = True
        self.assertIsNone(method.centerline_from_mask(mask))

        carapace[10:40, 50:110] = True
        curve = method.centerline_from_mask(mask)
        self.assertEqual(curve.shape, (400, 2))
        self.assertTrue(np.isfinite(curve).all())
