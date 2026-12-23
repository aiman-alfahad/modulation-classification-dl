import unittest

import numpy as np

from amc import ALPHABETS, MODULATIONS, ChannelConfig, DatasetConfig, generate_dataset, generate_waveform
from amc.channel import add_awgn, apply_channel
from amc.features import FEATURE_NAMES, cumulants, extract_features, matched_filter_symbols
from amc.models import (Conv1D, Dense, GlobalAvgPool, MaxPool1D, Network, ReLU, cross_entropy, make_cnn,
                        make_logreg, make_mlp)
from amc.signals import rrc_taps


class TestSignals(unittest.TestCase):
    def test_unit_power(self):
        rng = np.random.default_rng(0)
        for mod in MODULATIONS:
            x = generate_waveform(mod, 1024, 8, rng)
            self.assertEqual(len(x), 1024)
            self.assertAlmostEqual(np.mean(np.abs(x) ** 2), 1.0, places=9)
            y = apply_channel(x, 0.0, ChannelConfig(multipath=True), rng)
            self.assertAlmostEqual(np.mean(np.abs(y) ** 2), 1.0, places=9)

    def test_alphabets(self):
        self.assertEqual(len(ALPHABETS["BPSK"]), 2)
        self.assertEqual(len(ALPHABETS["QPSK"]), 4)
        self.assertEqual(len(ALPHABETS["8PSK"]), 8)
        self.assertEqual(len(ALPHABETS["16QAM"]), 16)
        self.assertEqual(len(ALPHABETS["64QAM"]), 64)
        self.assertEqual(len(ALPHABETS["PAM4"]), 4)
        for name, a in ALPHABETS.items():
            self.assertAlmostEqual(np.mean(np.abs(a) ** 2), 1.0, places=12, msg=name)
            self.assertEqual(len(np.unique(np.round(a, 9))), len(a), msg=name)
        for name in ("BPSK", "QPSK", "8PSK"):
            np.testing.assert_allclose(np.abs(ALPHABETS[name]), 1.0)
        np.testing.assert_allclose(ALPHABETS["BPSK"].imag, 0, atol=1e-12)
        np.testing.assert_allclose(ALPHABETS["PAM4"].imag, 0, atol=1e-12)
        # 16QAM levels are {-3,-1,1,3}/sqrt(10)
        np.testing.assert_allclose(np.unique(np.round(ALPHABETS["16QAM"].real * np.sqrt(10), 9)), [-3, -1, 1, 3])

    def test_matched_filter_recovers_symbols(self):
        # Noise-free 16QAM through RRC tx + rx filter -> symbols close to the alphabet (Nyquist ISI-free).
        rng = np.random.default_rng(1)
        x = generate_waveform("16QAM", 2048, 8, rng)
        s = matched_filter_symbols(x[None], 8)[0]
        s = s / np.sqrt(np.mean(np.abs(s) ** 2))
        d = np.min(np.abs(s[:, None] - ALPHABETS["16QAM"][None, :]), axis=1)
        self.assertLess(np.max(d), 0.05)

    def test_rrc_unit_energy(self):
        h = rrc_taps(0.35, 8, 8)
        self.assertAlmostEqual(np.sum(h ** 2), 1.0)
        np.testing.assert_allclose(h, h[::-1])


class TestCumulants(unittest.TestCase):
    def _c(self, mod, n=200_000):
        rng = np.random.default_rng(2)
        s = rng.choice(ALPHABETS[mod], size=(1, n))
        return {k: v[0] for k, v in cumulants(s).items()}

    def test_bpsk(self):
        c = self._c("BPSK")
        self.assertAlmostEqual(c["C40"].real, -2.0, places=2)
        self.assertAlmostEqual(c["C42"].real, -2.0, places=2)
        self.assertAlmostEqual(c["C63"].real, 16.0, delta=0.1)

    def test_qpsk(self):
        c = self._c("QPSK")
        self.assertAlmostEqual(abs(c["C40"]), 1.0, places=2)
        self.assertAlmostEqual(c["C42"].real, -1.0, places=2)
        self.assertAlmostEqual(c["C63"].real, 4.0, delta=0.05)

    def test_16qam(self):
        c = self._c("16QAM")
        self.assertAlmostEqual(abs(c["C40"]), 0.68, delta=0.02)
        self.assertAlmostEqual(c["C42"].real, -0.68, delta=0.02)

    def test_8psk_c40_zero(self):
        c = self._c("8PSK")
        self.assertLess(abs(c["C40"]), 0.02)
        self.assertAlmostEqual(c["C42"].real, -1.0, places=2)


class TestChannel(unittest.TestCase):
    def test_awgn_snr(self):
        rng = np.random.default_rng(3)
        x = generate_waveform("QPSK", 200_000, 8, rng)
        for snr in (-10, 0, 10, 20):
            y = add_awgn(x, snr, rng)
            n = y - x
            measured = 10 * np.log10(np.mean(np.abs(x) ** 2) / np.mean(np.abs(n) ** 2))
            self.assertAlmostEqual(measured, snr, delta=0.1)


class TestDataset(unittest.TestCase):
    def test_shapes_and_determinism(self):
        cfg = DatasetConfig(snrs=(0, 10))
        X1, y1, s1 = generate_dataset(2, cfg, seed=5)
        X2, y2, s2 = generate_dataset(2, cfg, seed=5)
        X3, _, _ = generate_dataset(2, cfg, seed=6)
        self.assertEqual(X1.shape, (len(MODULATIONS) * 2 * 2, 2, 1024))
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(s1, s2)
        self.assertFalse(np.array_equal(X1, X3))

    def test_features_finite(self):
        cfg = DatasetConfig(snrs=(-10, 20))
        X, _, _ = generate_dataset(2, cfg, seed=0)
        F = extract_features(X[:, 0] + 1j * X[:, 1])
        self.assertEqual(F.shape, (len(X), len(FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(F)))


class TestModels(unittest.TestCase):
    def _blobs(self, n=300, d=5, k=3, seed=0):
        rng = np.random.default_rng(seed)
        centers = rng.normal(0, 5, (k, d))
        y = rng.integers(0, k, n)
        return centers[y] + rng.normal(0, 0.5, (n, d)), y

    def test_logreg_learns(self):
        F, y = self._blobs()
        m = make_logreg(F.shape[1], 3, seed=0).fit(F, y, epochs=100)
        self.assertGreater(np.mean(m.predict(F) == y), 0.97)

    def test_mlp_learns_and_is_deterministic(self):
        F, y = self._blobs(seed=1)
        m1 = make_mlp(F.shape[1], 3, seed=0).fit(F, y, epochs=20)
        m2 = make_mlp(F.shape[1], 3, seed=0).fit(F, y, epochs=20)
        self.assertGreater(np.mean(m1.predict(F) == y), 0.97)
        np.testing.assert_array_equal(m1.predict_proba(F), m2.predict_proba(F))

    def test_cnn_learns_trivial_task(self):
        # class 0: low-frequency tone, class 1: high-frequency tone
        rng = np.random.default_rng(0)
        n, L = 128, 64
        y = rng.integers(0, 2, n)
        f = np.where(y == 0, 0.02, 0.25)[:, None]
        t = np.arange(L)[None, :]
        ph = rng.uniform(0, 2 * np.pi, (n, 1))
        X = np.stack([np.cos(2 * np.pi * f * t + ph), np.sin(2 * np.pi * f * t + ph)], axis=1)
        X = X + 0.1 * rng.normal(size=X.shape)
        m = make_cnn(2, seed=0, lr=3e-3)
        m.fit(X, y, epochs=15)
        self.assertGreater(m.score(X, y), 0.95)

    def test_gradients(self):
        rng = np.random.default_rng(0)
        layers = [Conv1D(2, 3, 5, rng, np.float64), ReLU(), MaxPool1D(2), Conv1D(3, 4, 3, rng, np.float64), ReLU(),
                  GlobalAvgPool(), Dense(4, 3, rng, np.float64)]
        net = Network(layers, 3, dtype=np.float64)
        x = rng.normal(size=(4, 2, 16))
        y = np.array([0, 1, 2, 1])
        net.loss_and_grad(x, y)
        for p, g in net._params():
            for _ in range(4):
                i = tuple(rng.integers(0, s) for s in p.shape)
                old = p[i]
                p[i] = old + 1e-6
                lp, _ = cross_entropy(net.forward(x), y)
                p[i] = old - 1e-6
                lm, _ = cross_entropy(net.forward(x), y)
                p[i] = old
                num = (lp - lm) / 2e-6
                self.assertLess(abs(num - g[i]), 1e-5 * max(1.0, abs(num)))


if __name__ == "__main__":
    unittest.main()
