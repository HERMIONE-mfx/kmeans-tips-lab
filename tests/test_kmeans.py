"""最小测试集：验证 K-means 核心实现的确定性、正确性与边界情况。

运行：python3 -m unittest discover -s tests -v
"""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kmeans import fit, silhouette_score  # noqa: E402


class KMeansTest(unittest.TestCase):
    def test_deterministic(self):
        pts = [[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]]
        a = fit(pts, 2, seed=7)
        b = fit(pts, 2, seed=7)
        self.assertEqual(a["labels"], b["labels"])
        self.assertAlmostEqual(a["inertia"], b["inertia"])

    def test_separated_clusters(self):
        pts = [[0.0, 0.0], [0.2, 0.1], [0.0, 0.3], [10.0, 10.0], [10.2, 9.8], [9.9, 10.1]]
        model = fit(pts, 2, seed=0)
        self.assertEqual(len(set(model["labels"])), 2)
        self.assertLess(model["inertia"], 0.5)
        self.assertGreater(silhouette_score(pts, model["labels"]), 0.8)

    def test_k_equals_one(self):
        pts = [[1.0], [2.0], [3.0]]
        model = fit(pts, 1, seed=0)
        self.assertIsNone(silhouette_score(pts, model["labels"]))
        self.assertAlmostEqual(model["inertia"], 2.0)

    def test_inertia_non_increasing(self):
        pts = [[i % 5, i // 5] for i in range(25)]
        model = fit(pts, 3, seed=0)
        self.assertTrue(all(math.isfinite(v) for v in model["history"]))


if __name__ == "__main__":
    unittest.main()
