# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU 4-tile mosaic (``Mosaic._mosaic4`` of Ultralytics 8.4.9).

The tiles come from the per-rank ring buffer of decoded images (Ultralytics draws the three partners uniformly with
replacement from the last 64 images a worker loaded, the main image included). Two forms are provided:

- ``apply`` builds the explicit ``(2 * imgsz)^2`` uint8 canvas filled with 114, exactly like the CPU code.
- ``perspective.apply_mosaic`` warps straight from the ring tiles without materializing the canvas; it is bit-identical
  to ``perspective.apply(canvas, ...)`` and is the fast path for training.

Both share ``boxes``, the label math (normalized xywh -> xyxy, denormalize, tile offset, clip to the canvas, zero-area
boxes marked invalid), done in float32 in the same operation order as Ultralytics.

Ring protocol: ``ring.images`` is a ``(K, 3, h, w)`` uint8 RGB tensor and ``ring.labels[slot]`` is a ``(cls, bboxes)``
pair for the image in that slot (``cls`` (n,) or (n, 1) float32, ``bboxes`` (n, 4) float32 normalized xywh, any device).
A plain ``(images, labels)`` tuple is accepted too.

Parameters are drawn on the host (``np.random.Generator`` or CPU ``torch.Generator``); the returned tensors live on the
CPU so that ``apply`` can read them without a device sync.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .contract import FILL, Boxes, MosaicParams

# Host random draws ----------------------------------------------------------------------------------------------------


def rng_uniform(gen, low, high, size) -> np.ndarray:
    """``size`` float64 draws in [low, high) from a numpy ``Generator`` or a CPU ``torch.Generator``.

    ``low`` and ``high`` broadcast against ``size`` (per-column bounds are allowed).
    """
    if isinstance(gen, torch.Generator):
        u = torch.rand(size, generator=gen, dtype=torch.float64).numpy()
    elif isinstance(gen, np.random.Generator):
        u = gen.random(size)
    else:
        raise TypeError(f"gen must be np.random.Generator or torch.Generator, got {type(gen).__name__}")
    low, high = np.asarray(low, np.float64), np.asarray(high, np.float64)
    return low + (high - low) * u  # random.uniform(a, b) = a + (b - a) * random()


def rng_integers(gen, n: int, size) -> np.ndarray:
    """``size`` int64 draws uniform over [0, n)."""
    if isinstance(gen, torch.Generator):
        return torch.randint(0, n, size, generator=gen, dtype=torch.int64).numpy()
    if isinstance(gen, np.random.Generator):
        return gen.integers(0, n, size=size, dtype=np.int64)
    raise TypeError(f"gen must be np.random.Generator or torch.Generator, got {type(gen).__name__}")


def to_device(x: Any, device: torch.device | str, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Move a small host array/tensor to ``device`` without a device sync (pinned staging, non-blocking copy).

    A pageable host-to-device copy makes CUDA synchronize the stream first; staging through pinned memory avoids it.
    """
    t = torch.as_tensor(x, dtype=dtype)
    device = torch.device(device)
    if t.device == device:
        return t
    if device.type == "cuda" and t.device.type == "cpu":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


# Parameters -----------------------------------------------------------------------------------------------------------


def center_range(imgsz: int) -> tuple[int, int]:
    """Mosaic centre range [lo, hi): ``random.uniform(-b, 2 * imgsz + b)`` with ``b = -imgsz // 2``."""
    b = -imgsz // 2
    return -b, 2 * imgsz + b


def sample_params(main_slots: Any, ring_filled: int | Sequence[int], imgsz: int, gen) -> MosaicParams:
    """Draw mosaic partners and centres for V virtual samples (RNG order per sample: partners, yc, xc).

    Args:
        main_slots: (V,) ring slot of each virtual sample's main image (tile 0).
        ring_filled: Number of filled ring slots (slots ``0..n-1`` are valid), or the sequence of valid slots. The main
            images must already be in the ring: like Ultralytics' buffer, the partner pool includes them.
        imgsz: Training image size (canvas is ``2 * imgsz``).
        gen: ``np.random.Generator`` or CPU ``torch.Generator``; the global CUDA RNG is never used.

    Returns:
        (MosaicParams): CPU int64 tensors ``slots`` (V, 4) and ``center`` (V, 2) as (yc, xc).
    """
    main = torch.as_tensor(main_slots, dtype=torch.int64).reshape(-1).cpu().numpy()
    v = len(main)
    pool = np.arange(int(ring_filled)) if np.isscalar(ring_filled) else np.asarray(ring_filled, np.int64).reshape(-1)
    if not len(pool):
        raise ValueError("mosaic needs at least one filled ring slot")
    partners = pool[rng_integers(gen, len(pool), (v, 3))]  # random.choices(buffer, k=3): uniform, with replacement
    lo, hi = center_range(imgsz)
    c = rng_uniform(gen, lo, hi, (v, 2)).astype(np.int64)  # int() truncation; lo > 0 so this is floor. Column 0 = yc.
    slots = np.concatenate([main[:, None], partners], 1)
    return MosaicParams(slots=torch.from_numpy(slots), center=torch.from_numpy(c))


def tile_offsets(center: Any, tile_hw: tuple[int, int]) -> np.ndarray:
    """(V, 4, 2) int64 (padw, padh) of tiles 0..3 (top-left, top-right, bottom-left, bottom-right) for (yc, xc).

    With equal-size tiles ``_mosaic4`` reduces to a pure translation per tile: canvas[y, x] = tile[y - padh, x - padw].
    """
    c = torch.as_tensor(center).reshape(-1, 2).cpu().numpy().astype(np.int64)
    h, w = tile_hw
    yc, xc = c[:, 0], c[:, 1]
    padw = np.stack([xc - w, xc, xc - w, xc], 1)
    padh = np.stack([yc - h, yc - h, yc, yc], 1)
    return np.stack([padw, padh], -1)


# Boxes ----------------------------------------------------------------------------------------------------------------


def xywhn_to_xyxy(xywh: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """``ops.xywh2xyxy`` then ``Instances.denormalize(w, h)`` in float32, same operation order (scalar math only)."""
    cx, cy, bw, bh = xywh.unbind(1)
    hw, hh = bw / 2, bh / 2
    return torch.stack([(cx - hw) * w, (cy - hh) * h, (cx + hw) * w, (cy + hh) * h], 1)


def _ring_parts(ring) -> tuple[torch.Tensor, Sequence]:
    if isinstance(ring, (tuple, list)):
        return ring[0], ring[1]
    return ring.images, ring.labels


def boxes(slot_labels: Sequence, params: MosaicParams, imgsz: int, tile_hw: tuple[int, int] | None = None) -> Boxes:
    """Mosaic box math for V virtual samples (``Mosaic._update_labels`` + ``_cat_labels``), float32.

    Args:
        slot_labels: ``slot_labels[slot] = (cls, bboxes_xywhn)`` for every slot in ``params.slots``.
        params: Mosaic parameters (CPU tensors).
        imgsz: Training image size; boxes are clipped to the ``2 * imgsz`` canvas.
        tile_hw: (h, w) of the tile images (default ``(imgsz, imgsz)``).

    Returns:
        (Boxes): canvas-frame ``xyxy`` in tile order 0..3 per sample, ``owner`` = virtual-sample row, ``valid`` False
            for boxes whose clipped area is zero. On the device of the label tensors.
    """
    h, w = tile_hw or (imgsz, imgsz)
    slots = params.slots.reshape(-1, 4).tolist()
    pads = tile_offsets(params.center, (h, w))  # (V, 4, 2)
    cls_l, box_l, counts = [], [], []
    for row in slots:
        for s in row:
            c, b = slot_labels[s]
            cls_l.append(torch.as_tensor(c).reshape(-1))
            box_l.append(torch.as_tensor(b).reshape(-1, 4))
            counts.append(box_l[-1].shape[0])
    v = len(slots)
    device = box_l[0].device if box_l else torch.device("cpu")
    if not sum(counts):
        z = torch.zeros(0, device=device)
        return Boxes(z.view(0, 4), z, z.long(), z.bool())
    cls = torch.cat([c.to(device, torch.float32) for c in cls_l])
    xywh = torch.cat([b.to(device, torch.float32) for b in box_l])
    rep = torch.as_tensor(counts)
    owner = torch.repeat_interleave(torch.arange(v).repeat_interleave(4), rep)
    pad = torch.repeat_interleave(torch.from_numpy(pads.reshape(-1, 2)).float(), rep, 0)  # exact: |pad| < 2^24
    owner, pad = to_device(owner, device), to_device(pad, device)
    # ops.xywh2xyxy (float32), Instances.denormalize(w, h), Instances.add_padding(padw, padh)
    xyxy = xywhn_to_xyxy(xywh, w, h) + pad.repeat(1, 2)
    xyxy = xyxy.clamp(0, 2 * imgsz)  # Instances.clip(2 * imgsz, 2 * imgsz)
    valid = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) > 0  # remove_zero_area_boxes
    return Boxes(xyxy=xyxy, cls=cls, owner=owner, valid=valid)


# Pixels ---------------------------------------------------------------------------------------------------------------


def canvas(images: torch.Tensor, params: MosaicParams, imgsz: int) -> torch.Tensor:
    """Build the (V, 3, 2 * imgsz, 2 * imgsz) uint8 mosaic canvases from ring ``images`` (K, 3, h, w).

    Pure copies plus the 114 fill, so the result is bit-identical to ``_mosaic4``. Slice bounds are read from the CPU
    parameter tensors: no device sync.
    """
    h, w = images.shape[-2:]
    s2 = 2 * imgsz
    slots = params.slots.reshape(-1, 4).tolist()
    pads = tile_offsets(params.center, (h, w)).tolist()
    out = torch.full((len(slots), images.shape[1], s2, s2), FILL, dtype=torch.uint8, device=images.device)
    for i, row in enumerate(slots):
        for k, s in enumerate(row):
            padw, padh = pads[i][k]
            x1a, y1a = max(padw, 0), max(padh, 0)
            x2a, y2a = min(padw + w, s2), min(padh + h, s2)
            if x2a > x1a and y2a > y1a:
                out[i, :, y1a:y2a, x1a:x2a] = images[s, :, y1a - padh : y2a - padh, x1a - padw : x2a - padw]
    return out


def apply(ring, params: MosaicParams, imgsz: int | None = None) -> tuple[torch.Tensor, Boxes]:
    """Mosaic of V virtual samples: (canvas uint8 (V, 3, 2 * imgsz, 2 * imgsz), canvas-frame ``Boxes``).

    Args:
        ring: Ring buffer (see module docstring) or ``(images, labels)``.
        params: From ``sample_params``.
        imgsz: Training image size (default: the ring image width).
    """
    images, labels = _ring_parts(ring)
    imgsz = imgsz or images.shape[-1]
    with torch.autocast(images.device.type, enabled=False):
        return canvas(images, params, imgsz), boxes(labels, params, imgsz, tuple(images.shape[-2:]))
