#!/usr/bin/env python3
"""Parameters and forward FLOPs of the network and the two ablation controls for one 1x4x128^3 patch.

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode (one multiply-add = 2 FLOPs), as in the paper
(33.96 M parameters and about 2,486 GFLOPs for the 3D Haar-DWT U-Net++ with base width 24).
Inference per BraTS case uses 18 windows x 8 flips = 144 forward passes.
Usage: python scripts/efficiency.py [--device cpu|cuda]"""
import sys, json, argparse, pathlib, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.model import WaveletUNetPlusPlus                              # noqa: E402


def flops_per_forward(model, shape, device):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(shape, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
    res = {}
    for name, down in (("haar_dwt", "dwt3d"), ("maxpool_projection", "maxpool3d_matched"), ("space_to_depth", "space_to_depth")):
        # inference network (the deep-supervision heads are used only during training)
        m = WaveletUNetPlusPlus(4, 3, downsample=down, base_filters=24, norm="group").to(a.device).eval()
        params = sum(p.numel() for p in m.parameters())
        res[name] = dict(params_M=round(params / 1e6, 2), gflops_per_forward=round(flops_per_forward(m, (1, 4, 128, 128, 128), a.device) / 1e9, 1))
        print(name, res[name], flush=True)
    out = ROOT / "outputs"; out.mkdir(exist_ok=True); (out / "efficiency.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
