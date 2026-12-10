# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU RandomPerspective (Ultralytics 8.4.9).

Image: an exact re-implementation of ``cv2.warpPerspective(img, M, dsize, borderValue=114)`` (INTER_LINEAR,
BORDER_CONSTANT) as OpenCV 4.10 computes it, not an approximation through ``grid_sample``:

1. ``M`` is inverted on the host in float64 with OpenCV's own formula (``cv::invert``, 3x3 direct case).
2. For every output pixel the source coordinate is computed in float64 in OpenCV's operation order (including its
   64-pixel column blocks) and rounded half-to-even to 1/32 pixel (``INTER_BITS = 5``).
3. The four neighbours are blended with integer weights ``(32 - ax) * (32 - ay)`` etc. (they sum to 1024) and the sum
   is rounded half up: ``(acc + 512) >> 10``. Neighbours outside the source read 114.

This is integer arithmetic on uint8, so there is no float canvas and no 200 MB fp32 copy of the 4096^2 mosaic. On CUDA
it runs as one Triton kernel per call (FMA contraction disabled so the float64 coordinates round like OpenCV's); a pure
torch version with identical math serves CPU and checks the kernel. ``affine=True`` reproduces ``cv2.warpAffine``
instead (Ultralytics uses it when the ``perspective`` hyperparameter is 0).

Boxes: corner transform ``[x, y, 1] @ M.T`` and homogeneous divide in float32, axis-aligned hull, clip to the output,
then ``box_candidates`` (``wh_thr=2``, ``ar_thr=100``, ``area_thr=0.1``) AND-ed into ``Boxes.valid`` (no compaction,
no host sync).

``apply_mosaic`` fuses ``mosaic.apply`` and the warp: it samples the virtual canvas straight from the ring tiles and is
bit-identical to ``apply(mosaic.canvas(...))``. The close-mosaic variant is ``apply`` on the decoded ``imgsz`` image
(``src_hw = out_hw = (imgsz, imgsz)``, ``C = -imgsz / 2``); ``rows`` lets it read the images in place from the ring.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from . import mosaic as _mosaic
from .contract import FILL, Boxes, MosaicParams, PerspectiveParams
from .mosaic import rng_uniform, to_device

try:  # Triton ships with CUDA builds of torch; CPU-only installs use the torch path
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on the install
    HAS_TRITON = False

INTER_BITS = 5  # OpenCV: source coordinates are quantized to 1/32 px
INTER_TAB = 1 << INTER_BITS
_INT_MIN, _INT_MAX = -2147483648.0, 2147483647.0


# Parameters -----------------------------------------------------------------------------------------------------------


def _block_w(ho: int, wo: int) -> int:
    """Column block width of ``cv::warpPerspective`` (BLOCK_SZ = 32): 64 for outputs of at least 16 x 64 pixels."""
    return min(32 * 32 // min(32 // 2, ho), wo)


def draw_bounds(hyp) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the eight draws (px, py, a, sc, shx, shy, tx_frac, ty_frac) for ``hyp``."""
    p, d, s, sh, t = (float(getattr(hyp, k)) for k in ("perspective", "degrees", "scale", "shear", "translate"))
    lo = np.array([-p, -p, -d, 1 - s, -sh, -sh, 0.5 - t, 0.5 - t])
    hi = np.array([p, p, d, 1 + s, sh, sh, 0.5 + t, 0.5 + t])
    return lo, hi


def build_matrix(draws: Sequence[float], src_hw: tuple[int, int], out_hw: tuple[int, int]) -> np.ndarray:
    """3x3 float32 ``M = T @ S @ R @ P @ C`` exactly as ``RandomPerspective.affine_transform`` builds it."""
    px, py, a, s, shx, shy, tx, ty = (float(x) for x in draws)
    C = np.eye(3, dtype=np.float32)
    C[0, 2] = -src_hw[1] / 2
    C[1, 2] = -src_hw[0] / 2
    P = np.eye(3, dtype=np.float32)
    P[2, 0] = px
    P[2, 1] = py
    R = np.eye(3, dtype=np.float32)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)
    S = np.eye(3, dtype=np.float32)
    S[0, 1] = math.tan(shx * math.pi / 180)
    S[1, 0] = math.tan(shy * math.pi / 180)
    T = np.eye(3, dtype=np.float32)
    T[0, 2] = tx * out_hw[1]
    T[1, 2] = ty * out_hw[0]
    return T @ S @ R @ P @ C


def params_from_draws(draws: Any, src_hw: tuple[int, int], out_hw: tuple[int, int]) -> PerspectiveParams:
    """``PerspectiveParams`` (CPU tensors) from (V, 8) draws, for a source of ``src_hw`` warped to ``out_hw``."""
    d = np.asarray(torch.as_tensor(draws, dtype=torch.float64).reshape(-1, 8).cpu())
    m = np.stack([build_matrix(row, src_hw, out_hw) for row in d]) if len(d) else np.zeros((0, 3, 3), np.float32)
    return PerspectiveParams(
        draws=torch.from_numpy(d.copy()), M=torch.from_numpy(m), sc=torch.from_numpy(d[:, 3].astype(np.float32))
    )


def sample_params(v: int, src_hw: tuple[int, int], out_hw: tuple[int, int], hyp, gen) -> PerspectiveParams:
    """Draw RandomPerspective parameters for ``v`` images (Ultralytics' ranges).

    Args:
        v: Number of images (virtual samples).
        src_hw: Source (h, w): the ``2 * imgsz`` mosaic canvas, or the ``imgsz`` image after close_mosaic.
        out_hw: Output (h, w), ``(imgsz, imgsz)`` in both phases.
        hyp: Hyperparameters with ``degrees``, ``translate``, ``scale``, ``shear``, ``perspective``.
        gen: ``np.random.Generator`` or CPU ``torch.Generator`` (the global CUDA RNG is never used).
    """
    lo, hi = draw_bounds(hyp)
    return params_from_draws(rng_uniform(gen, lo, hi, (v, 8)), src_hw, out_hw)


def _cv_inverse(m: np.ndarray, affine: bool) -> np.ndarray:
    """Inverse maps as ``cv2.warpPerspective`` (``cv::invert``, 3x3 direct formula) / ``cv2.warpAffine`` compute them.

    Returns (V, 9) float64; for ``affine`` the last row is [0, 0, 1].
    """
    m = m.astype(np.float64).reshape(-1, 3, 3)
    out = np.zeros((len(m), 9), np.float64)
    for i, a in enumerate(m):
        if affine:  # cv::warpAffine inline inversion of M[:2]
            d = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
            d = 1.0 / d if d != 0 else 0.0
            a11, a22 = a[1, 1] * d, a[0, 0] * d
            a12, a21 = a[0, 1] * -d, a[1, 0] * -d
            b1 = -a11 * a[0, 2] - a12 * a[1, 2]
            b2 = -a21 * a[0, 2] - a22 * a[1, 2]
            out[i] = (a11, a12, b1, a21, a22, b2, 0.0, 0.0, 1.0)
            continue
        d = (
            a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
            - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
            + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
        )
        if d == 0:
            continue  # cv::invert leaves a singular matrix zero-filled
        d = 1.0 / d
        out[i] = (
            (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]) * d,
            (a[0, 2] * a[2, 1] - a[0, 1] * a[2, 2]) * d,
            (a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]) * d,
            (a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]) * d,
            (a[0, 0] * a[2, 2] - a[0, 2] * a[2, 0]) * d,
            (a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]) * d,
            (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]) * d,
            (a[0, 1] * a[2, 0] - a[0, 0] * a[2, 1]) * d,
            (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]) * d,
        )
    return out


def inverse_maps(params: PerspectiveParams, affine: bool = False) -> np.ndarray:
    """(V, 9) float64 host inverse maps of ``params.M`` (read from the CPU: keep params on the host)."""
    return _cv_inverse(params.M.detach().cpu().numpy(), affine)


# Pixels: torch reference ----------------------------------------------------------------------------------------------


def _quantized_coords(minv: Sequence[float], out_hw: tuple[int, int], affine: bool, device) -> tuple:
    """Integer source coordinates (in 1/32 px) of every output pixel, OpenCV 4.10 order of operations."""
    ho, wo = out_hw
    m = [float(x) for x in minv]
    f64 = torch.float64
    xs = torch.arange(wo, device=device)
    y = torch.arange(ho, device=device, dtype=f64).view(ho, 1)
    if affine:  # cv::WarpAffineInvoker, AB_BITS = 10, round_delta = 16
        x = xs.to(f64).view(1, wo)
        x0 = torch.round(((m[1] * y + m[2]) * 1024).clamp(_INT_MIN, _INT_MAX)).long() + 16
        y0 = torch.round(((m[4] * y + m[5]) * 1024).clamp(_INT_MIN, _INT_MAX)).long() + 16
        ix = (x0 + torch.round((m[0] * x * 1024).clamp(_INT_MIN, _INT_MAX)).long()) >> 5
        iy = (y0 + torch.round((m[3] * x * 1024).clamp(_INT_MIN, _INT_MAX)).long()) >> 5
        return ix, iy
    # cv::WarpPerspectiveInvoker: X0 = M0 * xb + M1 * y + M2 per 64-column block, then X = X0 + M0 * x1
    bw = _block_w(ho, wo)
    xb = ((xs // bw) * bw).to(f64).view(1, wo)
    x1 = xs.to(f64).view(1, wo) - xb
    big_x = ((m[0] * xb + m[1] * y) + m[2]) + m[0] * x1
    big_y = ((m[3] * xb + m[4] * y) + m[5]) + m[3] * x1
    w = ((m[6] * xb + m[7] * y) + m[8]) + m[6] * x1
    w = torch.where(w != 0, INTER_TAB / w, torch.zeros_like(w))
    ix = torch.round((big_x * w).clamp(_INT_MIN, _INT_MAX)).long()
    iy = torch.round((big_y * w).clamp(_INT_MIN, _INT_MAX)).long()
    return ix, iy


def _warp_torch(
    src: torch.Tensor,
    minv: np.ndarray,
    out_hw: tuple[int, int],
    affine: bool,
    rows: Sequence[int] | None = None,
    mosaic: tuple[np.ndarray, np.ndarray, int] | None = None,
) -> torch.Tensor:
    """Pure torch warp (any device), one image at a time. ``mosaic = (slots, centers, imgsz)`` samples ring tiles."""
    v = minv.shape[0]
    c, hs, ws = src.shape[1:]
    out = torch.empty((v, c, *out_hw), dtype=torch.uint8, device=src.device)
    flat = src.reshape(src.shape[0], c, hs * ws)
    for i in range(v):
        ix, iy = _quantized_coords(minv[i], out_hw, affine, src.device)
        sx, sy, ax, ay = ix >> INTER_BITS, iy >> INTER_BITS, ix & (INTER_TAB - 1), iy & (INTER_TAB - 1)
        acc = torch.full((c, *out_hw), 512, dtype=torch.int32, device=src.device)
        for dy, dx, wgt in (
            (0, 0, (32 - ax) * (32 - ay)),
            (0, 1, ax * (32 - ay)),
            (1, 0, (32 - ax) * ay),
            (1, 1, ax * ay),
        ):
            xx, yy = sx + dx, sy + dy
            if mosaic is None:
                inb = (xx >= 0) & (xx < ws) & (yy >= 0) & (yy < hs)
                row = torch.full_like(xx, i if rows is None else int(rows[i]))
                tx, ty = xx, yy
            else:
                slots, centers, imgsz = mosaic
                yc, xc = int(centers[i][0]), int(centers[i][1])
                right, bottom = xx >= xc, yy >= yc
                tx = xx - torch.where(right, xc, xc - ws)
                ty = yy - torch.where(bottom, yc, yc - hs)
                inb = (xx >= 0) & (xx < 2 * imgsz) & (yy >= 0) & (yy < 2 * imgsz)
                inb &= (tx >= 0) & (tx < ws) & (ty >= 0) & (ty < hs)
                lut = torch.as_tensor(np.asarray(slots[i], np.int64), device=src.device)
                row = lut[right.long() + 2 * bottom.long()]
            idx = (ty.clamp(0, hs - 1) * ws + tx.clamp(0, ws - 1)).reshape(-1)
            vals = flat[row.reshape(-1), :, idx].T.reshape(c, *out_hw).to(torch.int32)  # (c, ho, wo)
            vals = torch.where(inb.unsqueeze(0), vals, FILL)
            acc += vals * wgt.to(torch.int32).unsqueeze(0)
        out[i] = (acc >> 10).to(torch.uint8)
    return out


# Pixels: Triton kernel ------------------------------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _neighbour(xx, yy, v, slots_ptr, yc, xc, row, hs, ws, ch, cw, valid, FUSED: tl.constexpr):
        """Flat pixel offset (without channel) and in-bounds mask of source neighbour (xx, yy)."""
        if FUSED:
            right = xx >= xc
            bottom = yy >= yc
            tx = xx - tl.where(right, xc, xc - ws)
            ty = yy - tl.where(bottom, yc, yc - hs)
            inb = (xx >= 0) & (xx < cw) & (yy >= 0) & (yy < ch) & (tx >= 0) & (tx < ws) & (ty >= 0) & (ty < hs)
            k = right.to(tl.int32) + 2 * bottom.to(tl.int32)
            slot = tl.load(slots_ptr + v * 4 + k, mask=valid & inb, other=0).to(tl.int64)
            off = slot * 3 * hs * ws + ty.to(tl.int64) * ws + tx
        else:
            inb = (xx >= 0) & (xx < ws) & (yy >= 0) & (yy < hs)
            off = row * 3 * hs * ws + yy.to(tl.int64) * ws + xx
        return off, inb & valid

    @triton.jit
    def _warp_kernel(
        src_ptr,
        out_ptr,
        minv_ptr,
        rows_ptr,
        slots_ptr,
        ctr_ptr,
        hs,
        ws,
        ho,
        wo,
        bw,
        ch,
        cw,
        AFFINE: tl.constexpr,
        FUSED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        v = tl.program_id(1).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        npix = ho * wo
        valid = offs < npix
        oy = offs // wo
        ox = offs - oy * wo
        yf = oy.to(tl.float64)
        mp = minv_ptr + v * 9
        m0 = tl.load(mp + 0)
        m1 = tl.load(mp + 1)
        m2 = tl.load(mp + 2)
        m3 = tl.load(mp + 3)
        m4 = tl.load(mp + 4)
        m5 = tl.load(mp + 5)
        if AFFINE:
            xf = ox.to(tl.float64)
            x0 = libdevice.rint(tl.minimum(tl.maximum((m1 * yf + m2) * 1024.0, -2147483648.0), 2147483647.0)).to(
                tl.int32
            )
            y0 = libdevice.rint(tl.minimum(tl.maximum((m4 * yf + m5) * 1024.0, -2147483648.0), 2147483647.0)).to(
                tl.int32
            )
            ad = libdevice.rint(tl.minimum(tl.maximum(m0 * xf * 1024.0, -2147483648.0), 2147483647.0)).to(tl.int32)
            bd = libdevice.rint(tl.minimum(tl.maximum(m3 * xf * 1024.0, -2147483648.0), 2147483647.0)).to(tl.int32)
            ix = (x0 + 16 + ad) >> 5
            iy = (y0 + 16 + bd) >> 5
        else:
            m6 = tl.load(mp + 6)
            m7 = tl.load(mp + 7)
            m8 = tl.load(mp + 8)
            xbi = (ox // bw) * bw
            xb = xbi.to(tl.float64)
            x1 = (ox - xbi).to(tl.float64)
            bx = ((m0 * xb + m1 * yf) + m2) + m0 * x1
            by = ((m3 * xb + m4 * yf) + m5) + m3 * x1
            w = ((m6 * xb + m7 * yf) + m8) + m6 * x1
            w = tl.where(w != 0.0, 32.0 / w, 0.0)
            ix = libdevice.rint(tl.minimum(tl.maximum(bx * w, -2147483648.0), 2147483647.0)).to(tl.int32)
            iy = libdevice.rint(tl.minimum(tl.maximum(by * w, -2147483648.0), 2147483647.0)).to(tl.int32)
        sx = ix >> 5
        sy = iy >> 5
        ax = ix & 31
        ay = iy & 31
        row = v
        yc = (v * 0).to(tl.int32)
        xc = (v * 0).to(tl.int32)
        if FUSED:
            yc = tl.load(ctr_ptr + v * 2).to(tl.int32)
            xc = tl.load(ctr_ptr + v * 2 + 1).to(tl.int32)
        else:
            row = tl.load(rows_ptr + v).to(tl.int64)
        o00, k00 = _neighbour(sx, sy, v, slots_ptr, yc, xc, row, hs, ws, ch, cw, valid, FUSED)
        o01, k01 = _neighbour(sx + 1, sy, v, slots_ptr, yc, xc, row, hs, ws, ch, cw, valid, FUSED)
        o10, k10 = _neighbour(sx, sy + 1, v, slots_ptr, yc, xc, row, hs, ws, ch, cw, valid, FUSED)
        o11, k11 = _neighbour(sx + 1, sy + 1, v, slots_ptr, yc, xc, row, hs, ws, ch, cw, valid, FUSED)
        w00 = (32 - ax) * (32 - ay)
        w01 = ax * (32 - ay)
        w10 = (32 - ax) * ay
        w11 = ax * ay
        plane = hs * ws
        out_base = out_ptr + v * 3 * npix + offs
        for c in tl.static_range(3):
            acc = tl.load(src_ptr + o00 + c * plane, mask=k00, other=114).to(tl.int32) * w00
            acc += tl.load(src_ptr + o01 + c * plane, mask=k01, other=114).to(tl.int32) * w01
            acc += tl.load(src_ptr + o10 + c * plane, mask=k10, other=114).to(tl.int32) * w10
            acc += tl.load(src_ptr + o11 + c * plane, mask=k11, other=114).to(tl.int32) * w11
            tl.store(out_base + c * npix, ((acc + 512) >> 10).to(tl.uint8), mask=valid)


def _use_triton(t: torch.Tensor) -> bool:
    return HAS_TRITON and t.is_cuda


def _warp_triton(src, minv_dev, out_hw, affine, rows_dev=None, slots_dev=None, ctr_dev=None, imgsz=0):
    v = minv_dev.shape[0]
    ho, wo = out_hw
    hs, ws = src.shape[-2:]
    out = torch.empty((v, 3, ho, wo), dtype=torch.uint8, device=src.device)
    if v == 0:
        return out
    dummy = minv_dev  # unused pointer arguments
    block = 1024
    grid = (triton.cdiv(ho * wo, block), v)
    with torch.cuda.device(src.device):
        _warp_kernel[grid](
            src,
            out,
            minv_dev,
            rows_dev if rows_dev is not None else dummy,
            slots_dev if slots_dev is not None else dummy,
            ctr_dev if ctr_dev is not None else dummy,
            hs,
            ws,
            ho,
            wo,
            _block_w(ho, wo),
            2 * imgsz,
            2 * imgsz,
            AFFINE=bool(affine),
            FUSED=slots_dev is not None,
            BLOCK=block,
            num_warps=8,
            enable_fp_fusion=False,  # round float64 coordinates like OpenCV: no mul+add -> fma contraction
        )
    return out


# Pixels: public -------------------------------------------------------------------------------------------------------


def warp(
    src: torch.Tensor,
    params: PerspectiveParams,
    out_hw: tuple[int, int],
    affine: bool = False,
    rows: Any = None,
) -> torch.Tensor:
    """Warp uint8 (N, 3, Hs, Ws) images with ``params.M`` to (V, 3, *out_hw), exactly like OpenCV.

    Args:
        src: Source images. Row ``rows[i]`` (default ``i``) is warped with ``params.M[i]``.
        params: Perspective parameters (host tensors).
        out_hw: Output (h, w).
        affine: Reproduce ``cv2.warpAffine`` (hyperparameter ``perspective == 0``) instead of ``warpPerspective``.
        rows: Optional (V,) host sequence of source rows, e.g. ring slots in the close-mosaic phase.
    """
    if src.dtype != torch.uint8 or src.dim() != 4 or src.shape[1] != 3:
        raise ValueError(f"expected uint8 (N, 3, H, W) images, got {tuple(src.shape)} {src.dtype}")
    src = src.contiguous()
    minv = inverse_maps(params, affine)
    out_hw = (int(out_hw[0]), int(out_hw[1]))
    rows_np = np.arange(len(minv)) if rows is None else np.asarray(torch.as_tensor(rows).cpu(), np.int64).reshape(-1)
    if _use_triton(src):
        dev = src.device
        return _warp_triton(src, to_device(minv, dev), out_hw, affine, rows_dev=to_device(rows_np, dev))
    return _warp_torch(src, minv, out_hw, affine, rows=rows_np)


def warp_mosaic(
    images: torch.Tensor,
    mparams: MosaicParams,
    params: PerspectiveParams,
    imgsz: int,
    out_hw: tuple[int, int] | None = None,
    affine: bool = False,
) -> torch.Tensor:
    """Fused mosaic + warp: sample the virtual ``2 * imgsz`` canvas of ``mparams`` straight from ring ``images``.

    Bit-identical to ``warp(mosaic.canvas(images, mparams, imgsz), params, out_hw)`` without building the canvas.
    """
    if images.dtype != torch.uint8 or images.dim() != 4 or images.shape[1] != 3:
        raise ValueError(f"expected uint8 (K, 3, H, W) ring images, got {tuple(images.shape)} {images.dtype}")
    images = images.contiguous()
    out_hw = (imgsz, imgsz) if out_hw is None else (int(out_hw[0]), int(out_hw[1]))
    minv = inverse_maps(params, affine)
    slots = mparams.slots.reshape(-1, 4).cpu().numpy().astype(np.int64)
    centers = mparams.center.reshape(-1, 2).cpu().numpy().astype(np.int64)
    if _use_triton(images):
        dev = images.device
        return _warp_triton(
            images,
            to_device(minv, dev),
            out_hw,
            affine,
            slots_dev=to_device(slots, dev),
            ctr_dev=to_device(centers, dev),
            imgsz=imgsz,
        )
    return _warp_torch(images, minv, out_hw, affine, mosaic=(slots, centers, imgsz))


# Boxes ----------------------------------------------------------------------------------------------------------------


def boxes_from_labels(labels: Sequence, hw: tuple[int, int]) -> Boxes:
    """``Boxes`` of decoded ``hw`` images from per-image ``(cls, bboxes_xywhn)`` labels (close-mosaic phase).

    Reproduces ``LetterBox`` at ratio 1 with no padding (a no-op for ``imgsz`` images) followed by
    ``RandomPerspective``'s ``convert_bbox("xyxy")`` + ``denormalize``; boxes are not clipped (Ultralytics does not
    clip here either). ``owner`` is the position in ``labels``.
    """
    h, w = hw
    cls_l, box_l, counts = [], [], []
    for c, b in labels:
        cls_l.append(torch.as_tensor(c).reshape(-1))
        box_l.append(torch.as_tensor(b).reshape(-1, 4))
        counts.append(box_l[-1].shape[0])
    device = box_l[0].device if box_l else torch.device("cpu")
    if not sum(counts):
        z = torch.zeros(0, device=device)
        return Boxes(z.view(0, 4), z, z.long(), z.bool())
    cls = torch.cat([c.to(device, torch.float32) for c in cls_l])
    xywh = torch.cat([b.to(device, torch.float32) for b in box_l])
    owner = to_device(torch.repeat_interleave(torch.arange(len(counts)), torch.as_tensor(counts)), device)
    xyxy = _mosaic.xywhn_to_xyxy(xywh, w, h)
    return Boxes(xyxy=xyxy, cls=cls, owner=owner, valid=torch.ones_like(cls, dtype=torch.bool))


def box_candidates(box1: torch.Tensor, box2: torch.Tensor, wh_thr=2, ar_thr=100, area_thr=0.1, eps=1e-16):
    """``RandomPerspective.box_candidates`` on (N, 4) xyxy float32 tensors (all comparisons strict)."""
    w1, h1 = box1[:, 2] - box1[:, 0], box1[:, 3] - box1[:, 1]
    w2, h2 = box2[:, 2] - box2[:, 0], box2[:, 3] - box2[:, 1]
    ar = torch.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)


def transform_boxes(boxes: Boxes, params: PerspectiveParams, out_hw: tuple[int, int], affine: bool = False) -> Boxes:
    """``apply_bboxes`` + ``Instances.clip`` + ``box_candidates`` for ``boxes`` in the source frame (float32).

    ``boxes.owner`` indexes ``params``; the candidate filter is AND-ed into ``valid``.
    """
    xyxy = boxes.xyxy
    dev = xyxy.device
    if not xyxy.shape[0]:
        return Boxes(xyxy.reshape(0, 4).float(), boxes.cls, boxes.owner, boxes.valid)
    m = to_device(params.M, dev, torch.float32)[boxes.owner]  # (N, 3, 3)
    sc = to_device(params.sc, dev, torch.float32)[boxes.owner]  # (N,)
    x1, y1, x2, y2 = xyxy.unbind(1)
    xs = torch.stack([x1, x2, x1, x2], 1)  # corners x1y1, x2y2, x1y2, x2y1 (Ultralytics order)
    ys = torch.stack([y1, y2, y2, y1], 1)
    px = m[:, 0, 0:1] * xs + m[:, 0, 1:2] * ys + m[:, 0, 2:3]
    py = m[:, 1, 0:1] * xs + m[:, 1, 1:2] * ys + m[:, 1, 2:3]
    if not affine:
        pz = m[:, 2, 0:1] * xs + m[:, 2, 1:2] * ys + m[:, 2, 2:3]
        px, py = px / pz, py / pz
    ho, wo = out_hw
    new = torch.stack([px.amin(1), py.amin(1), px.amax(1), py.amax(1)], 1)
    new = torch.stack(
        [new[:, 0].clamp(0, wo), new[:, 1].clamp(0, ho), new[:, 2].clamp(0, wo), new[:, 3].clamp(0, ho)], 1
    )
    keep = box_candidates(xyxy * sc[:, None], new)
    return Boxes(xyxy=new, cls=boxes.cls, owner=boxes.owner, valid=boxes.valid & keep)


# Stage API ------------------------------------------------------------------------------------------------------------


def apply(
    img: torch.Tensor,
    boxes: Boxes,
    params: PerspectiveParams,
    out_hw: tuple[int, int] = (2048, 2048),
    affine: bool = False,
    rows: Any = None,
) -> tuple[torch.Tensor, Boxes]:
    """RandomPerspective of V images: (uint8 (V, 3, *out_hw), transformed ``Boxes``).

    Mosaic phase: ``img`` is the (V, 3, 2 * imgsz, 2 * imgsz) canvas, ``out_hw = (imgsz, imgsz)``. Close-mosaic phase:
    ``img`` holds the decoded imgsz images (``rows`` selects them, e.g. ring slots) and ``boxes`` come from
    ``boxes_from_labels``. Parameters must be built for the same source size (``sample_params(v, src_hw, ...)``).
    """
    with torch.autocast(img.device.type, enabled=False):
        out = warp(img, params, out_hw, affine, rows)
        return out, transform_boxes(boxes, params, out_hw, affine)


def apply_mosaic(
    ring,
    mparams: MosaicParams,
    params: PerspectiveParams,
    imgsz: int,
    out_hw: tuple[int, int] | None = None,
    affine: bool = False,
    boxes: Boxes | None = None,
) -> tuple[torch.Tensor, Boxes]:
    """Fused ``mosaic.apply`` + ``apply``: (uint8 (V, 3, *out_hw), output-frame ``Boxes``), no canvas in memory.

    Args:
        ring: Ring buffer (``images`` (K, 3, h, w) uint8 and ``labels`` per slot) or ``(images, labels)``.
        mparams: Mosaic parameters; ``params`` must be built for ``src_hw = (2 * imgsz, 2 * imgsz)``.
        params: Perspective parameters.
        imgsz: Training image size.
        out_hw: Output (h, w), default ``(imgsz, imgsz)``.
        affine: ``cv2.warpAffine`` semantics (``perspective == 0``).
        boxes: Precomputed canvas-frame boxes (``mosaic.boxes``); computed from ``ring.labels`` when None.
    """
    images, labels = _mosaic._ring_parts(ring)
    out_hw = (imgsz, imgsz) if out_hw is None else out_hw
    with torch.autocast(images.device.type, enabled=False):
        if boxes is None:
            boxes = _mosaic.boxes(labels, mparams, imgsz, tuple(images.shape[-2:]))
        out = warp_mosaic(images, mparams, params, imgsz, out_hw, affine)
        return out, transform_boxes(boxes, params, out_hw, affine)
