# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""``gpu_photometric``: the GPU photometric stages behind the parity harness.

Covers ``mixup``, ``hsv``, ``flip`` and ``format`` (matched parameters) plus ``mixup_random``, ``hsv_random`` and
``flip_random`` (own host ``np.random.Generator`` draws, compared by distribution). Inputs are converted to what the
GPU pipeline holds between stages (uint8 NCHW RGB on the device, packed ``xyxy`` boxes with ``owner``/``valid``), the
stage runs on the whole list as one batch per image size, and the result goes back as a ``Sample`` / ``Formatted``.

Run: ``GPU_AUG_IMPL=gpu_photometric python3 -m pytest tests/gpu_aug``.
"""

from __future__ import annotations

import numpy as np

from ..registry import StageImpl, register
from ..samples import Formatted, Sample


def _torch():
    import torch

    return torch


def _img(s: Sample, device: str):
    """Canonical sample image as uint8 (3, H, W) RGB on ``device``."""
    torch = _torch()
    c = s.canonical()
    return torch.from_numpy(np.ascontiguousarray(c.img[..., ::-1].transpose(2, 0, 1))).to(device), c


def _pack(canon: list[Sample], device: str):
    """Packed boxes (``xyxy``, ``cls``, ``owner``, ``valid``) of canonical samples, ``owner`` = list position."""
    torch = _torch()
    xyxy = np.concatenate([c.bboxes.reshape(-1, 4) for c in canon] or [np.zeros((0, 4))]).astype(np.float32)
    cls = np.concatenate([c.cls.reshape(-1) for c in canon] or [np.zeros(0)]).astype(np.float32)
    owner = np.concatenate(
        [np.full(len(c.bboxes), i, np.int64) for i, c in enumerate(canon)] or [np.zeros(0, np.int64)]
    )
    from ultralytics.data.gpu_augment.contract import Boxes

    return Boxes(
        xyxy=torch.from_numpy(xyxy).to(device),
        cls=torch.from_numpy(cls).to(device),
        owner=torch.from_numpy(owner).to(device),
        valid=torch.ones(len(owner), dtype=torch.bool, device=device),
    )


def _unpack(img, boxes, i: int, **flags) -> Sample:
    """Image ``i`` of a batch and its valid boxes as an RGB CHW ``Sample`` (absolute ``xyxy``)."""
    keep = (boxes.owner == i) & boxes.valid
    return Sample(img=img[i], bboxes=boxes.xyxy[keep], cls=boxes.cls[keep], layout="chw", channels="rgb", **flags)


MAX_BATCH = 16  # images per GPU call: a training batch is 8, and 16 x 12 MiB keeps the harness well under 1 GB


def _batches(items: list, key):
    """Indices of ``items`` grouped by ``key(item)`` (image size) in chunks of ``MAX_BATCH``, order preserved."""
    groups: dict = {}
    for i, it in enumerate(items):
        groups.setdefault(key(it), []).append(i)
    return [g[k : k + MAX_BATCH] for g in groups.values() for k in range(0, len(g), MAX_BATCH)]


@register("gpu_photometric")
class GpuPhotometric(StageImpl):
    """MixUp, RandomHSV, RandomFlip and Format from ``ultralytics.data.gpu_augment``."""

    # Matched parameters ---------------------------------------------------------------------------------------------

    def mixup(self, pairs, params):
        from ultralytics.data.gpu_augment.contract import MixupParams

        from ultralytics.data.gpu_augment import mixup

        torch = _torch()
        out: list = [None] * len(pairs)
        for idx in _batches(pairs, lambda p: (p[0].hw, p[1].hw)):
            a = [_img(pairs[i][0], self.device) for i in idx]
            b = [_img(pairs[i][1], self.device) for i in idx]
            img, ca = torch.stack([x for x, _ in a]), [c for _, c in a]
            img2, cb = torch.stack([x for x, _ in b]), [c for _, c in b]
            p = MixupParams(
                owner=torch.arange(len(idx)), r=torch.tensor([params[i].r for i in idx], dtype=torch.float64)
            )
            res, boxes = mixup.apply(img, _pack(ca, self.device), img2, _pack(cb, self.device), p)
            for j, i in enumerate(idx):
                out[i] = _unpack(res, boxes, j)
        return out

    def hsv(self, samples, params):
        from ultralytics.data.gpu_augment.contract import HSVParams

        from ultralytics.data.gpu_augment import hsv

        torch = _torch()
        out: list = [None] * len(samples)
        for idx in _batches(samples, lambda s: s.hw):
            conv = [_img(samples[i], self.device) for i in idx]
            img = torch.stack([x for x, _ in conv])
            gains = torch.from_numpy(np.stack([params[i].gains for i in idx]))
            res = hsv.apply(img, HSVParams(gains=gains))
            boxes = _pack([c for _, c in conv], self.device)
            for j, i in enumerate(idx):
                out[i] = _unpack(res, boxes, j)
        return out

    def flip(self, samples, params):
        from ultralytics.data.gpu_augment import flip_format

        torch = _torch()
        out: list = [None] * len(samples)
        for idx in _batches(samples, lambda s: s.hw):
            conv = [_img(samples[i], self.device) for i in idx]
            img = torch.stack([x for x, _ in conv])
            h, w = img.shape[-2:]
            lr = torch.tensor([params[i].lr for i in idx])
            ud = torch.tensor([params[i].ud for i in idx])
            res = flip_format.flip(img, lr=lr, ud=ud)
            boxes = _pack([c for _, c in conv], self.device)
            boxes.xyxy = flip_format.flip_boxes(boxes.xyxy, boxes.owner, w, h, lr=lr, ud=ud)
            for j, i in enumerate(idx):
                out[i] = _unpack(res, boxes, j)
        return out

    def format(self, samples, params):
        from ultralytics.data.gpu_augment import flip_format

        torch = _torch()
        out: list = [None] * len(samples)
        for idx in _batches(samples, lambda s: s.hw):
            conv = [_img(samples[i], self.device) for i in idx]
            img = torch.stack([x for x, _ in conv])
            swap = torch.tensor([params[i].swap for i in idx])
            batch = flip_format.apply(img, _pack([c for _, c in conv], self.device), swap=swap)
            for j, i in enumerate(idx):
                m = batch["batch_idx"] == j
                out[i] = Formatted(img=batch["img"][j], bboxes=batch["bboxes"][m], cls=batch["cls"][m])
        return out

    # Own randomness -------------------------------------------------------------------------------------------------

    def mixup_random(self, pairs, seed):
        from ultralytics.data.gpu_augment import mixup

        from ..params import MixUpParams

        p = mixup.sample_params(np.arange(len(pairs)), np.random.default_rng(seed))
        return self.mixup(pairs, [MixUpParams(r=float(r)) for r in p.r])

    def hsv_random(self, samples, hyp, seed):
        from ultralytics.data.gpu_augment import hsv

        from ..params import HSVParams

        gh = (hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)
        g = hsv.sample_params(len(samples), np.random.default_rng(seed), *gh).gains.numpy()
        # HSVParams stores the unit draw; gains = u * hyp, recovered exactly enough for distribution tests
        u = [tuple(float(g[i, k] / gh[k]) if gh[k] else 0.0 for k in range(3)) for i in range(len(samples))]
        return self.hsv(samples, [HSVParams(u=ui, gains_hyp=gh) for ui in u])

    def flip_random(self, samples, hyp, seed):
        from ultralytics.data.gpu_augment import flip_format

        from ..params import FlipParams

        rng = np.random.default_rng(seed)
        lr = flip_format.sample_params(len(samples), rng, hyp.fliplr).lr.numpy()
        ud = rng.random(len(samples)) < hyp.flipud
        return self.flip(samples, [FlipParams(ud=bool(u), lr=bool(v)) for u, v in zip(ud, lr)])
