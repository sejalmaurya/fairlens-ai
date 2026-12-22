import unittest
import pandas as pd
from model import audit,load_data
class Tests(unittest.TestCase):
    def test_known_gap(self):
        data=pd.DataFrame({"group":["A","A","B","B"],"y_true":[0,1,0,1],"score":[0.8,0.9,0.1,0.2]})
        t,s=audit(data)
        self.assertEqual(s["demographic_parity_gap"],1)
        self.assertEqual(s["equalized_odds_gap"],1)
        self.assertEqual(s["accuracy"],0.5)
    def test_missing_class(self):
        _,s=audit(pd.DataFrame({"group":["A","B"],"y_true":[0,0],"score":[0.2,0.6]}))
        self.assertTrue(pd.isna(s["equalized_odds_gap"]))
    def test_invalid_score(self):
        with self.assertRaises(ValueError): audit(pd.DataFrame({"group":["A"],"y_true":[1],"score":[1.5]}))
    def test_sample(self):
        t,s=audit(load_data())
        self.assertEqual(t["count"].sum(),150)
