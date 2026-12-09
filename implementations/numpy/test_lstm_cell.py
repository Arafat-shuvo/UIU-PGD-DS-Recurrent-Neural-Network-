import unittest
import numpy as np
from lstm_cell import LSTM
class TestLSTM(unittest.TestCase):
    def test_shapes_and_gate_ranges(self):
        m=LSTM(4,6,seed=4); y,(h,c),cache=m.forward(np.ones((3,5,4)))
        self.assertEqual(y.shape,(3,5,6)); self.assertEqual(h.shape,(3,6)); self.assertEqual(c.shape,(3,6))
        self.assertEqual(len(cache),5)
        for step in cache:
            for gate in ("i","f","o"): self.assertTrue(np.all((step[gate]>=0)&(step[gate]<=1)))
            self.assertTrue(np.all(np.abs(step["g"])<=1))
    def test_invalid_input(self):
        with self.assertRaises(ValueError): LSTM(2,3).forward(np.ones((2,2)))
if __name__=="__main__": unittest.main()
