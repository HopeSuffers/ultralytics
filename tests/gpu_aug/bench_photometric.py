# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Per-batch timing of the GPU photometric stages at the training shape: 8 x 3 x 2048 x 2048 uint8.

Run on an otherwise idle GPU (timings are meaningless next to other GPU work)::

    PYTHONPATH=$PWD python3 -m tests.gpu_aug.bench_photometric [--batch 8] [--iters 50]

Reports, per stage, the median GPU time between CUDA events and the median host wall time of one call (call +
synchronize), after warm-up. Inputs are random images and ~12 boxes per image, like the mosaic phase.
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
import time

import numpy as np
import torch
from ultralytics.data.gpu_augment.contract import Boxes

from ultralytics.data.gpu_augment import flip_format, hsv, mixup


def _time(fn, iters: int) -> tuple[float, float]:
    """(median GPU ms, median wall ms) over ``iters`` calls."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    gpu, wall = [], []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1e3)
        gpu.append(s.elapsed_time(e))
    return statistics.median(gpu), statistics.median(wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    B, S, dev = args.batch, args.imgsz, "cuda:0"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    img = torch.randint(0, 256, (B, 3, S, S), dtype=torch.uint8, device=dev)
    part = torch.randint(0, 256, (B, 3, S, S), dtype=torch.uint8, device=dev)
    n = 12 * B
    xy = torch.rand(n, 2, device=dev) * (S - 64)
    boxes = Boxes(
        xyxy=torch.cat((xy, xy + 8 + torch.rand(n, 2, device=dev) * 50), 1),
        cls=torch.randint(0, 2, (n,), device=dev).float(),
        owner=torch.arange(n, device=dev) % B,
        valid=torch.rand(n, device=dev) > 0.1,
    )
    pboxes = Boxes(boxes.xyxy[:12], boxes.cls[:12], torch.zeros(12, dtype=torch.int64, device=dev), boxes.valid[:12])
    gains = hsv.sample_params(B, rng)
    flip = flip_format.sample_params(B, rng)
    mp1 = mixup.sample_params([0], rng)
    mp8 = mixup.sample_params(np.arange(B), rng)
    luts = hsv.hsv_luts(gains.gains, dev)

    rows = {
        "trainer baseline: img.float() / 255": lambda: img.float() / 255,
        "hsv.apply (u8 -> u8)": lambda: hsv.apply(img, gains),
        "hsv eager torch (reference)": lambda: hsv.random_hsv_torch(img, luts),
        "mixup.apply, 1 partner (p=.15 -> ~1.2/batch)": lambda: mixup.apply(img, boxes, part[:1], pboxes, mp1),
        f"mixup.apply, {B} partners (worst case)": lambda: mixup.apply(
            img, boxes, part, dataclasses.replace(boxes), mp8
        ),
        "flip_format.apply (flip + float /255 + boxes)": lambda: flip_format.apply(img, boxes, flip=flip),
        "flip_format.apply, channels_last": lambda: flip_format.apply(img, boxes, flip=flip, channels_last=True),
        "flip_format.apply + fused hsv (one pass)": lambda: flip_format.apply(img, boxes, flip=flip, hsv=gains),
        "same, channels_last": lambda: flip_format.apply(img, boxes, flip=flip, hsv=gains, channels_last=True),
        "hsv.apply then flip_format.apply (two passes)": lambda: flip_format.apply(
            hsv.apply(img, gains), boxes, flip=flip
        ),
    }
    print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}, batch {B} x 3 x {S} x {S} uint8")
    print(f"{'stage':52s} {'GPU ms':>8s} {'wall ms':>8s}")
    for name, fn in rows.items():
        g, w = _time(fn, args.iters)
        print(f"{name:52s} {g:8.3f} {w:8.3f}")


if __name__ == "__main__":
    main()
