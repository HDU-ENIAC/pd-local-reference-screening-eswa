import unittest
from pathlib import Path
import numpy as np
import torch
from pd_screening.model import LocalReferenceNet, LogPowerSTFT, normalize_reference
from pd_screening.variants import LocalVariant
from pd_screening.calibration import threshold
from train import batches

ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(611013)

    def test_model_size_and_checkpoint_contract(self):
        net = LocalReferenceNet()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 163329)
        for seed in (611013, 611014, 611015):
            state = torch.load(ROOT/f'checkpoints/{seed}.pt', map_location='cpu', weights_only=True)
            net.load_state_dict(state, strict=True)
            for method in ('proposed', 'candidate', 'mean', 'global'):
                LocalVariant(method).load_state_dict(state, strict=True)

    def test_stft_and_temporal_outputs(self):
        tf = LogPowerSTFT()
        x = tf(torch.randn(2, 512))
        r = tf(torch.randn(8, 512))[None]
        self.assertEqual(tuple(x.shape), (2, 32, 128))
        a = LocalReferenceNet().eval()
        b = LocalVariant('proposed').eval()
        b.load_state_dict(a.state_dict())
        ix = torch.zeros(2, dtype=torch.long)
        with torch.no_grad():
            torch.testing.assert_close(a(x, r, ix), b(x, r, ix), rtol=0, atol=0)
            self.assertEqual(tuple(a.window_scores(x, r, ix).shape), (2,))

    def test_normal_only_scale(self):
        rng = np.random.default_rng(5)
        x, r = rng.normal(size=(2, 512)), rng.normal(size=(8, 512))
        xn, rn, scale = normalize_reference(x, r)
        _, _, changed = normalize_reference(100*x, r)
        self.assertEqual(scale, changed)
        expected = np.std(np.concatenate([r[:, :32], r[:, 448:]], 1).reshape(-1))
        self.assertAlmostEqual(scale, expected)
        np.testing.assert_allclose(xn, x/scale, rtol=1e-6)

    def test_calibration_rank_and_strict_boundary(self):
        self.assertEqual(threshold(np.arange(128)), 122.)
        self.assertTrue(np.isinf(threshold(np.arange(32), .01)))
        self.assertEqual(int((np.arange(128) > threshold(np.arange(128))).sum()), 5)

    def test_batch_schedule(self):
        a = batches(611013)
        self.assertEqual(a.shape, (4200, 64))
        self.assertTrue(np.all(a[:, :32] < 9216))
        self.assertTrue(np.all(a[:, 32:] >= 9216))
        np.testing.assert_array_equal(a, batches(611013))


if __name__ == '__main__':
    unittest.main()
