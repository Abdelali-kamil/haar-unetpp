#!/usr/bin/env python3
"""SWA continuation of a finished run.

Starts from the frozen weights, trains --epochs more epochs at a CONSTANT learning rate with a fresh AdamW, and
updates an equal-weight running average of the weights at the end of every epoch (torch.optim.swa_utils.AveragedModel).
For BatchNorm models the averaged model's running statistics are then recomputed with one pass over the training
loader (cumulative average, momentum=None). No validation set is consulted: the candidate is the final average.
Training step = train_brats.py's (same loss, deep-supervision weights, accumulation, clipping, AMP).
Resumable: <tag>_swa_last.pth carries model, optimizer, scaler, average and epoch; the result is <tag>_swa_final.pth.
"""
import argparse, datetime, json, os, sys
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_brats as tb  # noqa: E402  (same directory; its main() is guarded)


def bn_update(model, loader, device, use_amp):
    """Recompute BatchNorm running statistics as a cumulative average over one pass of `loader`."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    momenta = {m: m.momentum for m in bns}
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    was_training = model.training; model.train()
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    model(x)
            else:
                model(x)
    for m in bns:
        m.momentum = momenta[m]
    model.train(was_training)
    return len(bns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="frozen checkpoint to start from")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--norm", default="batch", choices=("batch", "instance"))
    ap.add_argument("--normalisation", default="minmax", choices=("minmax", "zscore"))
    ap.add_argument("--aug", default="standard", choices=("standard",))
    ap.add_argument("--downsample", default="dwt3d")
    ap.add_argument("--base-filters", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--clip-norm", type=float, default=2.0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-batches", type=int, default=0, help="smoke test only: stop each epoch after N batches")
    # ablation-split subset (with the split assertions) and the arm's own loss.
    ap.add_argument("--train-ids", default=None)
    ap.add_argument("--oof-ids", default=None)
    ap.add_argument("--loss", default="focal_dice", choices=("focal_dice", "bce_batchdice"))
    a = ap.parse_args()

    tb.set_seed(a.seed); os.makedirs(a.save_dir, exist_ok=True)
    device = torch.device("cuda:0"); torch.backends.cudnn.benchmark = True
    use_amp = True; scaler = torch.amp.GradScaler("cuda")
    train_ds, val_ds, _ = tb.get_brats_train_val(seed=a.seed, data_aug=True, normalisation=a.normalisation, aug_mode=a.aug)
    if a.train_ids:
        from brats_gbm.paths import BRATS_DIR, SPLITS_DIR
        V = set(open(SPLITS_DIR / "brats2021_val.txt").read().split()); T = set(open(SPLITS_DIR / "brats2021_test.txt").read().split())
        from brats_gbm.splits import brats_split_3way
        tr3, va3, te3 = brats_split_3way(str(BRATS_DIR), seed=42)
        assert set(va3) == V and set(te3) == T and len(tr3) == 1000, "frozen split mismatch"
        ids = open(a.train_ids).read().split(); oof = open(a.oof_ids).read().split()
        assert len(set(ids)) == len(ids) and len(set(oof)) == len(oof), "duplicate ids in the split files"
        assert not (set(ids) & set(oof)) and set(ids) | set(oof) == set(tr3), "split files are not a partition of the 1,000"
        assert not ((set(ids) | set(oof)) & (V | T)), "a VAL or TEST id is in the split files"
        train_ds.datas = [d for d in train_ds.datas if d["id"] in set(ids)]
        assert sorted(d["id"] for d in train_ds.datas) == sorted(ids), "training subset not matched"
    print(f"[INFO] train={len(train_ds)} (validation is not used by this script)", flush=True)
    loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, collate_fn=tb.custom_collate,
                        num_workers=a.num_workers, pin_memory=True, persistent_workers=a.num_workers > 0)

    model = tb.WaveletUNetPlusPlus(downsample=a.downsample, deep_supervision=True, base_filters=a.base_filters,
                                   norm=a.norm).to(device)
    init = torch.load(a.init, map_location=device, weights_only=False)
    model.load_state_dict(init["model_state"], strict=True)
    icfg = init.get("config", {})
    for k, v in (("downsample", a.downsample), ("base_filters", a.base_filters), ("normalisation", a.normalisation)):
        assert icfg.get(k) == v, (k, icfg.get(k), v)
    assert (icfg.get("norm") or "batch") == a.norm, (icfg.get("norm"), a.norm)
    criterion = (tb.BCEBatchDiceLoss() if a.loss == "bce_batchdice" else tb.WeightedFocalDiceLoss(weight=[1.0, 1.0, 1.0])).to(device)
    ds_w = [0.25, 0.5, 0.75, 1.0]
    opt = optim.AdamW(model.parameters(), lr=a.lr)   # constant lr: no scheduler
    swa = AveragedModel(model)
    last = Path(a.save_dir) / f"{a.tag}_swa_last.pth"; final = Path(a.save_dir) / f"{a.tag}_swa_final.pth"
    start = 0
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["optim_state"])
        scaler.load_state_dict(ck["scaler_state"]); swa.load_state_dict(ck["swa_state"]); start = int(ck["epoch"])
        print(f"[INFO] resumed at epoch {start} (n_averaged={int(swa.n_averaged)})", flush=True)
    print(f"[INFO] init {a.init} (epoch {init.get('epoch')}); SWA {a.epochs} epochs, constant lr {a.lr}", flush=True)

    acc = max(1, a.accum_steps)
    for epoch in range(start + 1, a.epochs + 1):
        model.train(); opt.zero_grad(set_to_none=True); run, nb = 0.0, 0
        for bidx, batch in enumerate(loader):
            if a.max_batches and bidx >= a.max_batches:
                break
            x = batch["image"].to(device, non_blocking=True); y = batch["label"].to(device, non_blocking=True).float()
            with torch.amp.autocast("cuda"):
                loss = tb.compute_loss(criterion, model(x), y, ds_w) / acc
            scaler.scale(loss).backward(); run += float(loss.item()) * acc; nb += 1
            if (bidx + 1) % acc == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=a.clip_norm)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if nb % acc != 0:   # remainder step, as in train_brats.py
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=a.clip_norm)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        swa.update_parameters(model)
        print(f"[SWA] epoch {epoch}/{a.epochs} loss={run / max(1, nb):.4f} n_averaged={int(swa.n_averaged)} "
              f"{datetime.datetime.now().isoformat(timespec='seconds')}", flush=True)
        tmp = last.with_suffix(".tmp")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optim_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(), "swa_state": swa.state_dict()}, tmp)
        os.replace(tmp, last)

    n_bn = bn_update(swa.module, loader if not a.max_batches else [b for _, b in zip(range(a.max_batches), loader)],
                     device, use_amp)
    print(f"[INFO] BatchNorm layers recalibrated: {n_bn}", flush=True)
    cfg = dict(icfg); cfg.update(tag=f"{a.tag}_swa", swa=dict(init=a.init, init_epoch=init.get("epoch"), epochs=a.epochs,
               lr=a.lr, optimizer="AdamW (fresh, constant lr)", average="equal, end of every epoch",
               bn_update=n_bn > 0, n_averaged=int(swa.n_averaged), smoke=bool(a.max_batches), loss=a.loss,
               train_ids=a.train_ids),
               finished=datetime.datetime.now().isoformat(timespec="seconds"))
    torch.save({"epoch": a.epochs, "model_state": swa.module.state_dict(), "config": cfg}, final)
    print(f"[INFO] wrote {final}\n" + json.dumps(cfg["swa"], indent=1), flush=True)


if __name__ == "__main__":
    main()
