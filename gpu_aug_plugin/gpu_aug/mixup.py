# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU ``MixUp``: ``img = (img * r + img2 * (1 - r)).astype(uint8)``, boxes of the main image first.

Bit-exact with Ultralytics: the CPU blend is float64 ``a * r + b * (1 - r)`` truncated to uint8, and its result
depends only on the pixel pair ``(a, b)`` for a given ``r``. Per partner the 65,536 possible results are computed with
the same float64 operations (separate multiply and add kernels, so no fused multiply-add can change a rounding), then
the image is blended by a table lookup. That keeps the per-pixel work integer-only (one Triton kernel) and avoids
float64 image temporaries; ``a == b`` pixels such as the 114 fill come out exactly as numpy rounds them.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from .contract import Boxes, MixupParams
from .hsv import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

__all__ = ("apply", "blend", "blend_luts", "sample_params")


def sample_params(owner, gen: np.random.Generator):
    """Blend ratios ``r ~ Beta(32, 32)`` (float64, host) for the main rows ``owner`` that take a MixUp partner.

    Which samples mix, and with which partner image, is decided by the CPU loader (``JpegBytesDataset``); this draws ``r`` only.
    Returns ``MixupParams(owner=(Mx,) int64, r=(Mx,) float64)`` as CPU tensors.
    """
    owner = torch.as_tensor(owner, dtype=torch.int64).view(-1)
    r = gen.beta(32.0, 32.0, size=owner.numel()).astype(np.float64)
    return MixupParams(owner=owner, r=torch.from_numpy(r))


def blend_luts(r, device) -> torch.Tensor:
    """``(Mx, 65536)`` uint8 tables: entry ``a * 256 + b`` = ``uint8(a * r + b * (1 - r))`` in float64, per ratio."""
    r = torch.as_tensor(r, dtype=torch.float64)
    if r.device.type == "cpu" and torch.device(device).type == "cuda":
        r = r.pin_memory().to(device, non_blocking=True)
    r = r.to(device).view(-1, 1, 1)
    one_minus = 1.0 - r  # float64, same rounding as numpy's ``1 - r``
    a = torch.arange(256, dtype=torch.float64, device=device).view(1, 256, 1)
    b = a.view(1, 1, 256)
    ar = a * r  # separate kernels: each product rounded once, like numpy
    bs = b * one_minus
    val = ar + bs
    return val.to(torch.uint8).view(-1, 65536)  # truncation toward zero == numpy astype(uint8) for 0 <= val < 256


if HAS_TRITON:

    @triton.jit
    def _mixup_kernel(img_ptr, part_ptr, out_ptr, lut_ptr, owner_ptr, n, BLOCK: tl.constexpr):
        k = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        row = tl.load(owner_ptr + k)
        a = tl.load(img_ptr + row * n + offs, mask=mask, other=0).to(tl.int32)
        b = tl.load(part_ptr + k * n + offs, mask=mask, other=0).to(tl.int32)
        v = tl.load(lut_ptr + k * 65536 + a * 256 + b, mask=mask, other=0)
        tl.store(out_ptr + row * n + offs, v, mask=mask)


def blend(img: torch.Tensor, partner: torch.Tensor, owner, r, inplace: bool = False) -> torch.Tensor:
    """Blend ``partner[k]`` into ``img[owner[k]]`` with ratio ``r[k]``; rows not in ``owner`` are unchanged.

    Args:
        img: ``(B, C, H, W)`` uint8 main images.
        partner: ``(Mx, C, H, W)`` uint8 partner images (same C, H, W).
        owner: ``(Mx,)`` int64 distinct main rows.
        r: ``(Mx,)`` float64 ratios.
        inplace: Write into ``img`` instead of a copy.
    """
    out = img if inplace else img.clone()
    mx = partner.shape[0]
    if mx == 0:
        return out
    if partner.shape[1:] != img.shape[1:]:
        raise ValueError(f"partner shape {tuple(partner.shape)} does not match image {tuple(img.shape)}")
    dev = img.device
    owner = torch.as_tensor(owner, dtype=torch.int64)
    if owner.device.type == "cpu" and dev.type == "cuda":
        owner = owner.pin_memory().to(dev, non_blocking=True)
    owner = owner.to(dev)
    luts = blend_luts(r, dev)
    if HAS_TRITON and img.is_cuda:
        src = img.contiguous()
        if not out.is_contiguous():
            out = out.contiguous()
        n = src[0].numel()
        block = 2048
        with torch.cuda.device(dev):
            _mixup_kernel[(triton.cdiv(n, block), mx)](src, partner.contiguous(), out, luts, owner, n, BLOCK=block)
        return out
    a = out[owner].long()
    idx = a * 256 + partner.long()
    mixed = torch.stack([luts[k][idx[k]] for k in range(mx)])
    out[owner] = mixed
    return out


def apply(
    img: torch.Tensor,
    boxes: Boxes,
    img_partner: torch.Tensor,
    boxes_partner: Boxes | None,
    params: MixupParams,
    inplace: bool = False,
) -> tuple[torch.Tensor, Boxes]:
    """MixUp of a batch: returns ``(img, boxes)``.

    Args:
        img: ``(B, 3, H, W)`` uint8 main images (after perspective).
        boxes: Packed boxes of the main images (``xyxy``, ``cls``, ``owner`` in ``[0, B)``, ``valid``).
        img_partner: ``(Mx, 3, H, W)`` uint8 finished partner images.
        boxes_partner: Packed partner boxes, ``owner`` in ``[0, Mx)`` (partner row).
        params: ``owner`` ``(Mx,)`` main row per partner, ``r`` ``(Mx,)`` float64.
        inplace: Blend into ``img`` directly.

    The partner boxes are appended after the main boxes with their owner mapped to the main row, so after the final
    stable compaction each image lists its own boxes first, then its partner's, as ``Instances.concatenate`` does.
    No host sync; pixel math needs no autocast but runs with it disabled for uniformity.
    """
    with torch.autocast(img.device.type, enabled=False):
        out = blend(img, img_partner, params.owner, params.r, inplace=inplace)
        if boxes_partner is None or boxes_partner.xyxy.shape[0] == 0:
            return out, boxes
        dev = boxes.xyxy.device
        owner = torch.as_tensor(params.owner, dtype=torch.int64)
        if owner.device.type == "cpu" and dev.type == "cuda":
            owner = owner.pin_memory().to(dev, non_blocking=True)
        owner = owner.to(dev)
        merged = dataclasses.replace(
            boxes,
            xyxy=torch.cat((boxes.xyxy, boxes_partner.xyxy.to(boxes.xyxy.dtype)), 0),
            cls=torch.cat((boxes.cls, boxes_partner.cls.to(boxes.cls.dtype)), 0),
            owner=torch.cat((boxes.owner, owner[boxes_partner.owner]), 0),
            valid=torch.cat((boxes.valid, boxes_partner.valid), 0),
        )
        return out, merged
