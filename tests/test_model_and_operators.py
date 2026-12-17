"""Architecture checks: parameter counts reported in the paper, output shapes, deep supervision, and the identity
DWT(x) = M s2d(x) with M = P (I_C kron H8) orthogonal (Sect. 3.3)."""
import pathlib, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.model import WaveletUNetPlusPlus, DWT3D, space_to_depth3d, depth_to_space3d   # noqa: E402


def n_params(m): return sum(p.numel() for p in m.parameters())


def test_parameter_counts():
    assert n_params(WaveletUNetPlusPlus(4, 3, downsample="dwt3d", base_filters=24, norm="group")) == 33960891          # 33.96 M
    assert n_params(WaveletUNetPlusPlus(4, 3, downsample="space_to_depth", base_filters=24, norm="group")) == 33960891  # same function class
    assert n_params(WaveletUNetPlusPlus(4, 3, downsample="maxpool3d_matched", base_filters=24, norm="group")) == 34355451  # 34.36 M


def test_shapes_and_deep_supervision():
    torch.manual_seed(0); x = torch.randn(1, 4, 32, 32, 32)
    for down in ("dwt3d", "space_to_depth", "maxpool3d_matched"):
        m = WaveletUNetPlusPlus(4, 3, downsample=down, base_filters=8, norm="group", deep_supervision=True)
        m.eval(); assert m(x).shape == (1, 3, 32, 32, 32)
        m.train(); out = m(x); assert len(out) == 4 and all(o.shape == (1, 3, 32, 32, 32) for o in out)


def test_haar_equals_orthogonal_mixing_of_space_to_depth():
    torch.manual_seed(0); C = 3; x = torch.randn(2, C, 8, 8, 8, dtype=torch.float64)
    y = DWT3D()(x); s = space_to_depth3d(x)
    assert y.shape == s.shape == (2, 8 * C, 4, 4, 4)
    # least-squares M with y = M s at every position; it must be orthogonal (lossless, same function class)
    Y = y.permute(1, 0, 2, 3, 4).reshape(8 * C, -1).numpy(); S = s.permute(1, 0, 2, 3, 4).reshape(8 * C, -1).numpy()
    M = Y @ np.linalg.pinv(S)
    assert np.allclose(M @ S, Y, atol=1e-10) and np.allclose(M @ M.T, np.eye(8 * C), atol=1e-10)
    assert np.allclose(np.abs(M[np.abs(M) > 1e-9]), 1 / (2 * np.sqrt(2)))     # entries of H8 = H2 (x) H2 (x) H2
    assert torch.allclose(depth_to_space3d(s), x)                               # space-to-depth is invertible
