import unittest
from pathlib import Path

from inno_medical_eqm import ai4i, models


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (ROOT / "data/public/ai4i/ai4i2020.csv").exists(),
    "AI4I not downloaded",
)
class TestAI4I(unittest.TestCase):
    def test_load_shape_and_fit(self):
        X, y, t = ai4i.load_ai4i()
        self.assertEqual(len(X), 10000)
        self.assertEqual(X.shape[1], 8)
        self.assertIn(1, set(y))
        m = models.fit_logistic(X[:6000], y[:6000])
        p = models.predict_proba(m, X[8000:])
        self.assertEqual(len(p), 2000)
        self.assertGreater(models.auc_roc(y[8000:], p), 0.7)
