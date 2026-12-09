import unittest
import numpy as np
from gru_cell import GRU
class TestGRU(unittest.TestCase):
    def test_shapes_gates_and_update_equation(self):
        m=GRU(4,6,seed=3); y,h,cache=m.forward(np.ones((2,5,4)))
        self.assertEqual(y.shape,(2,5,6)); self.assertEqual(h.shape,(2,6)); self.assertEqual(len(cache),5)
        for t,s in enumerate(cache):
            self.assertTrue(np.all((s["reset"]>=0)&(s["reset"]<=1)))
            self.assertTrue(np.all((s["update"]>=0)&(s["update"]<=1)))
            expected=(1-s["update"])*s["previous_hidden"]+s["update"]*s["candidate"]
            np.testing.assert_allclose(s["hidden"],expected); np.testing.assert_allclose(y[:,t],expected)
    def test_invalid_input(self):
        with self.assertRaises(ValueError): GRU(4,6).forward(np.ones((2,4)))
if __name__=="__main__": unittest.main()
