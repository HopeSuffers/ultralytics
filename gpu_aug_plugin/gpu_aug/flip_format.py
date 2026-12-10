# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU ``RandomFlip`` + ``Format``: the last step of the GPU pipeline.

:func:`apply` turns an augmented uint8 RGB batch and its packed boxes into the batch the trainer consumes::

    {"img": float32 (B, 3, H, W) in [0, 1], "cls": float32 (N, 1), "bboxes": float32 (N, 4) xywhn,
     "batch_idx": float32 (N,)}

Images: one fused Triton pass (``hsv.photometric``) reads each uint8 pixel once and writes the mirrored float32
``x / 255`` (optionally channels_last, optionally with the HSV stage fused in, so HSV + flip + format is one kernel).
Boxes follow Ultralytics' float32 op order exactly: ``xyxy -> xywh`` (``(x1 + x2) / 2``, ``x2 - x1``), ``x = W - x``
for a horizontal flip (``y = H - y`` vertical), then ``/ W`` and ``/ H``. Invalid boxes are dropped and the rest are
grouped by image in their original order with one boolean compaction (the pipeline's only host sync) and a stable sort.
"""

from __future__ import annotations

import numpy as np
import torch

from .contract import Boxes, FlipParams
from .hsv import _gains_of, hsv_luts, photometric

__all__ = ("apply", "flip", "flip_boxes", "format_boxes", "sample_params")


def sample_params(n: int, gen: np.random.Generator, fliplr: float = 0.5):
    """Horizontal flip decisions ``U(0, 1) < fliplr`` for ``n`` images on the host: ``FlipParams(lr=(n,) bool)``."""
    return FlipParams(lr=torch.from_numpy(gen.random(n) < fliplr))


def _to(x, device, dtype=None):
    """Tensor on ``device`` (CPU sources are copied asynchronously from pinned memory: no host sync)."""
    t = torch.as_tensor(x)
    if dtype is not None:
        t = t.to(dtype)
    if t.device.type == "cpu" and torch.device(device).type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def _flags_of(flip, name: str):
    return getattr(flip, name, None) if flip is not None else None


def flip(img: torch.Tensor, lr=None, ud=None) -> torch.Tensor:
    """Mirror uint8 images per sample: ``lr`` / ``ud`` are ``(B,)`` bool (None = no flip)."""
    return photometric(img, lr=lr, ud=ud)


def flip_boxes(xyxy: torch.Tensor, owner: torch.Tensor, w: int, h: int, lr=None, ud=None) -> torch.Tensor:
    """Mirror absolute ``xyxy`` boxes of the flipped images (``Instances.fliplr``/``flipud`` in xyxy form)."""
    out = xyxy.clone()
    if lr is not None:
        m = _to(lr, xyxy.device, torch.bool)[owner]
        out[:, 0] = torch.where(m, w - xyxy[:, 2], xyxy[:, 0])
        out[:, 2] = torch.where(m, w - xyxy[:, 0], xyxy[:, 2])
    if ud is not None:
        m = _to(ud, xyxy.device, torch.bool)[owner]
        out[:, 1] = torch.where(m, h - xyxy[:, 3], xyxy[:, 1])
        out[:, 3] = torch.where(m, h - xyxy[:, 1], xyxy[:, 3])
    return out


def format_boxes(xyxy: torch.Tensor, owner: torch.Tensor, w: int, h: int, lr=None, ud=None) -> torch.Tensor:
    """Absolute ``xyxy`` -> flipped normalized ``xywh`` with Ultralytics' float32 op order (no compaction)."""
    dev = xyxy.device
    x1, y1, x2, y2 = xyxy.float().unbind(1)
    xc, yc, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1  # ops.xyxy2xywh
    if ud is not None:  # RandomFlip vertical: y = h - y
        yc = torch.where(_to(ud, dev, torch.bool)[owner], h - yc, yc)
    if lr is not None:  # RandomFlip horizontal: x = w - x
        xc = torch.where(_to(lr, dev, torch.bool)[owner], w - xc, xc)
    # Format: bboxes[:, [0, 2]] /= w on CPU is a true division; a device tensor divisor keeps it one
    # (a Python scalar divisor makes CUDA multiply by the reciprocal instead)
    wt = torch.full((), float(w), dtype=torch.float32, device=dev)
    ht = torch.full((), float(h), dtype=torch.float32, device=dev)
    return torch.stack((xc / wt, yc / ht, bw / wt, bh / ht), 1)


def apply(
    img: torch.Tensor,
    boxes: Boxes,
    flip: FlipParams | None = None,
    imgsz: int | None = None,
    hsv=None,
    swap=None,
    channels_last: bool = False,
) -> dict:
    """Flip + Format a batch into the trainer's standard keys (optionally with HSV fused into the same pass).

    Args:
        img: ``(B, 3, H, W)`` uint8 RGB.
        boxes: Packed boxes: ``xyxy`` float32 (N, 4) absolute in the ``(W, H)`` frame, ``cls`` (N,), ``owner`` (N,)
            int64 image row, ``valid`` (N,) bool.
        flip: ``FlipParams`` (``lr`` ``(B,)`` bool), or None. An object that also has ``ud`` gets the vertical flip too
            (``flipud`` is 0 in the reference config; supported for the harness).
        imgsz: Unused (the frame is ``img``'s own size); kept for the common stage signature.
        hsv: Optional ``HSVParams``/gains ``(B, 3)``: apply ``RandomHSV`` in the same kernel.
        swap: Optional ``(B,)`` bool, ``Format``'s BGR->RGB reversal per image; None = True for all (``bgr=0``).
            False keeps the CPU's BGR order, i.e. reverses this RGB tensor.
        channels_last: Return ``img`` in ``torch.channels_last`` memory format.

    Returns:
        dict with ``img`` float32 ``x / 255``, ``cls`` (N, 1), ``bboxes`` (N, 4) normalized xywh and ``batch_idx``
        (N,) float32, boxes grouped by image in input order. The boolean compaction is the one host sync.
    """
    del imgsz
    H, W = img.shape[-2:]
    dev = img.device
    lr, ud = _flags_of(flip, "lr"), _flags_of(flip, "ud")
    rev = None
    if swap is not None:
        rev = ~_to(swap, dev, torch.bool)
    with torch.autocast(dev.type, enabled=False):
        luts = hsv_luts(_gains_of(hsv), dev) if hsv is not None else None
        out = photometric(img, luts, lr=lr, ud=ud, rev=rev, out_float=True, channels_last=channels_last)
        owner = boxes.owner.to(dev)
        bxywh = format_boxes(boxes.xyxy, owner, W, H, lr=lr, ud=ud)
        # single compaction (the one host sync), then a stable regroup by image: per image the input order is kept
        idx = torch.nonzero(boxes.valid.to(dev)).view(-1)
        idx = idx[torch.sort(owner[idx], stable=True).indices]
        bxywh, cls, owner = bxywh[idx], boxes.cls.to(dev)[idx], owner[idx]
    return {
        "img": out,
        "cls": cls.float().view(-1, 1),
        "bboxes": bxywh,
        "batch_idx": owner.float(),
    }
