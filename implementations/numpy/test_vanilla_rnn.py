import unittest
import numpy as np
from vanilla_rnn import VanillaRNN
class TestVanillaRNN(unittest.TestCase):
    def test_forward_backward_shapes(self):
        m=VanillaRNN(3,5,seed=7); y,c=m.forward(np.ones((2,4,3)))
        self.assertEqual(y.shape,(2,4,5))
        g=m.backward(np.ones_like(y),c)
        self.assertEqual(g["W_xh"].shape,(3,5)); self.assertEqual(g["W_hh"].shape,(5,5))
        self.assertEqual(g["h0"].shape,(2,5))
    def test_invalid_input(self):
        with self.assertRaises(ValueError): VanillaRNN(3,5).forward(np.ones((2,3)))
if __name__=="__main__": unittest.main()
