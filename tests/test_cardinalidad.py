import _helpers
import unittest
import numpy as np
from algoritmos_llm.llm_greedy_km import run_llm_greedy_km
from algoritmos_llm.llm_km_milp import run_llm_km_milp
class TestCardinalidad(unittest.TestCase):
    def test_cuotas(self):
        x=np.array([[1,.1],[1,.2],[1,.3],[.1,1],[.2,1],[.3,1]])
        for fn in [run_llm_greedy_km,run_llm_km_milp]:
            for target in [[3,3],[2,4]]:
                with self.subTest(fn=fn.__name__,target=target):
                    r=fn(x,np.array([1,1,1,2,2,2]),np.eye(2),np.array(target));np.testing.assert_array_equal(r['cardinality_pred'],target);self.assertTrue(np.isin(r['y_predict'],[1,2]).all())
