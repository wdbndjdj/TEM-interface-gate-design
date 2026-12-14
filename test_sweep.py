"""Independent regression tests for Data S1, including a negative ablation control."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import unittest
from fractions import Fraction as F
import numpy as np
from scipy.special import ndtr
from sweep.models import INPUT, ROOT, OUT, ALL, load, model, PROFILES
from sweep.correlation import archive, matrices, estimate
from sweep.report import TOKENS, read, summarize
from sweep.enclose import cdf, whitener, FLOOR, ldl
from decision import evaluate, Z
from noise_stress import probability


class SweepTests(unittest.TestCase):
    def test_01_quiet_design(self):
        log_y, s = archive()
        rows = read("repeat_pairs.csv")
        first = np.arange(0, 774, 2)
        z = log_y[first+1]-log_y[first]
        lengths = np.sqrt(((z/s)**2).sum(axis=1))
        use = np.argsort(lengths)[:290]
        self.assertEqual({int(rows[i]["column_1"]) for i in use},
                         {int(r["column_1"]) for r in rows if int(r["retained"])})
        R = np.corrcoef(z[use].T)
        np.testing.assert_allclose(.9*R+.1*np.eye(20), matrices()["emp"], atol=3e-12)
        self.assertEqual(len(set(range(1, 776))-set(first+1)-set(first+2)), 1)
        for name, x in [("sample_covariance", np.cov(z[use].T)),
                        ("sample_correlation", R), ("design_covariance", matrices()["emp"]*np.outer(s, s))]:
            y = np.loadtxt(OUT/(name+".csv"), skiprows=1, delimiter=",")[:, 1:]
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-15)

    def test_02_whitening(self):
        for noise, R in matrices().items():
            gates = (1, 3, 6, 7, 14, 19)
            k = np.array(gates)-1
            M = R[np.ix_(k, k)]
            W = whitener(noise, gates)
            mid = (W.lo+W.hi)/2
            np.testing.assert_allclose(mid @ M @ mid.T, np.eye(len(k)), atol=3e-13)
            self.assertTrue(np.all(np.linalg.eigvalsh(M) >= float(FLOOR[noise])-1e-14))
            if noise != "ind":
                wrong = np.linalg.inv(np.linalg.cholesky(R))[np.ix_(k, k)]
                self.assertGreater(np.linalg.norm(wrong@M@wrong.T-np.eye(len(k))), .1)
        with self.assertRaises(AssertionError):
            ldl(np.array([[1., 2.], [2., 1.]]))

    def test_03_normal_bounds(self):
        for t in (-3.65, -1.68, -.18, 0., .35, 1.47, 2.95, 3.49):
            lo, hi = [float(cdf(F(str(t)), upper)) for upper in (False, True)]
            self.assertLessEqual(lo-2e-16, ndtr(t))
            self.assertGreaterEqual(hi+2e-16, ndtr(t))
            self.assertLess(hi-lo, 1e-12)

    def test_04_fixed_tests(self):
        # Independent floating-point conditional quadrature on a fixed, small
        # sample of means. These checks do not replace continuous proofs.
        rng = np.random.default_rng(60311)
        for token in TOKENS:
            w = load(INPUT/(token+".json"))
            proof = load(OUT/(token+".json"))
            C, v = model(w["profile"])
            idx = np.array(w["gates"])-1
            R = matrices()[w["noise"]][np.ix_(idx, idx)]
            W = np.linalg.inv(np.linalg.cholesky(R))
            # QR with the signs of the triangular pivots matches ordered GS.
            Q, T = np.linalg.qr(np.asarray(w["seed_rows"]).T)
            U = np.sign(np.diag(T))[:, None]*Q.T
            A, o = np.array(w["A"]), np.array(w["origin"])
            cert = proof["quadratic"]["polynomial"]
            h = float(cert["threshold_decimal"])
            for i in (0, 1):
                pts = [np.array(w["pair"][i]), np.zeros(5), *rng.choice([-1., 1.], (2, 5)),
                       *rng.uniform(-1., 1., (4, 5))]
                center = [(evaluate(C[i], p) + np.log1p(g)*v)[idx] for p in pts
                          for g in (.005, -.005, 0.)]
                m = (np.array(center) @ W.T-o) @ U.T
                result = probability(m, A, np.eye(4), n=10, threshold=h)
                if i == 0:
                    self.assertLessEqual(max(result), .05+1e-10, token)
                else:
                    self.assertGreaterEqual(min(result), cert["power_lower"]-1e-10, token)
                r = m[:, 0]-np.sum((m[:, 1:]@A)*m[:, 1:], axis=1)
                a2 = 4*((m[:, 1:]@A)**2).sum(axis=1)
                loss = (1-2*i)*(r-i*w["training"]["distance"])+w["K"][i]*a2
                self.assertLessEqual(max(loss), proof["quadratic"]["sides"][i]["epsilon"]+1e-10)

    def test_05_ablation_and_ranking(self):
        profiles, noise = summarize(write=False)
        for row in profiles:
            self.assertGreater(row["full_lower"], row["late_upper"])
            self.assertGreater(row["full_lower"], row["linear_upper"])
            self.assertAlmostEqual(row["drop_lower_pp"], 100*(row["full_lower"]-row["late_upper"]), 8)
            self.assertAlmostEqual(row["drop_upper_pp"], 100*(row["full_upper"]-row["late_lower"]), 8)
        self.assertEqual([a["min_count_80"] for a in noise[:3]], [15, "none", 5])
        self.assertEqual(len({a["best_15_omitted"] for a in noise[:3]}), 3)
        self.assertLess(max(float(x["difference"]) for x in read("wire_crosscheck.csv")), 6e-6)
        c = [r for r in read("correlation_sensitivity.csv") if r["variant"] == "ridge_20"][0]
        self.assertLess(float(c["n5_same_pair_ceiling"]), .8)
        self.assertGreater(float(c["n5_null"]), .05)

    def test_06_match_direct_shares(self):
        # Independently use unrounded full-signal wire outputs.
        labels = {}
        for k in PROFILES:
            y = np.array([float(r["nominal"]) for r in read("gate_contrasts.csv") if r["regime"] == k])
            a = next(t for t in read("direct_summary.csv") if t["regime"] == k)
            w = next(t for t in read("wire_crosscheck.csv") if t["regime"] == k and t["contrast"] == "nominal")
            share = 100*(y[:6]@y[:6])/(y@y)
            wire = 100*(float(w["wire_first6"])/float(w["wire_all"]))**2
            self.assertTrue(float(a["share_lower_percent"]) <= share <= float(a["share_upper_percent"]))
            self.assertLess(abs(wire/share-1.), 2e-5)
            labels[k] = share
        self.assertTrue(labels["C"] < labels["D"] < labels["A"] < .002 < 3 < labels["B"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    unittest.main(verbosity=2)
