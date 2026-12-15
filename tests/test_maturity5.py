import json
import unittest
from pathlib import Path

from inno_medical_eqm import cmapss, conformal, models


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (ROOT / "data/public/cmapss/train_FD001.txt").exists(),
    "C-MAPSS not downloaded",
)
class TestCmapssPipeline(unittest.TestCase):
    def test_load_and_features(self):
        train = cmapss.load_train("FD001")
        self.assertGreater(len(train), 1000)
        ds = cmapss.build_unit_dataset(train, window=20, horizon=30)
        self.assertEqual(len(ds), 100)
        X, y, u = cmapss.concat_units(ds, [1, 2, 3])
        self.assertEqual(len(X), len(y))
        self.assertTrue(set(y).issubset({0, 1}))

    def test_conformal_threshold_bounds_negatives(self):
        rng = __import__("numpy").random.default_rng(0)
        scores = rng.uniform(0, 1, 500)
        y = (scores > 0.7).astype(int)
        thr = conformal.conformal_threshold(scores, y, alpha=0.1)
        fpr = ((scores[y == 0] >= thr).mean())
        self.assertLessEqual(fpr, 0.15)

    def test_logistic_auc_reasonable_on_subset(self):
        train = cmapss.load_train("FD001")
        ds = cmapss.build_unit_dataset(train, window=30, horizon=30)
        Xtr, ytr, _ = cmapss.concat_units(ds, list(range(1, 41)))
        Xte, yte, _ = cmapss.concat_units(ds, list(range(81, 101)))
        m = models.fit_logistic(Xtr, ytr)
        p = models.predict_proba(m, Xte)
        auc = models.auc_roc(yte, p)
        self.assertGreater(auc, 0.75)


@unittest.skipUnless(
    (ROOT / "results/results.json").exists(),
    "results.json not generated yet",
)
class TestResultsConsistency(unittest.TestCase):
    def test_results_have_maturity_5_and_honesty(self):
        r = json.loads((ROOT / "results/results.json").read_text())
        self.assertEqual(r["maturity_level"], 5)
        self.assertIn("NOT clinical", r["claim"])
        self.assertIn("turbofan", r["domain_transfer"].lower())
        self.assertGreater(r["headline_metrics"]["fd001_auc"], 0.8)
        self.assertTrue((ROOT / "results/figures/fig1_fd001_score_hist.png").exists())
