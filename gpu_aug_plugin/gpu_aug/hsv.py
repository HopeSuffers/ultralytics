# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU ``RandomHSV``, bit-exact with OpenCV 4.10 uint8 HSV and Ultralytics' lookup tables.

Images are ``torch.uint8`` NCHW **RGB** tensors. The CPU transform works on BGR; the HSV round trip is symmetric in
that respect because the channel roles are mapped explicitly (``b = img[:, 2]``, ``g = img[:, 1]``, ``r = img[:, 0]``).

The work is one fused Triton kernel (:func:`photometric`) that reads each pixel once and can also mirror the image
(``RandomFlip``), reverse channel order and write the trainer's float32 ``/ 255`` image in NCHW or channels_last
layout, so HSV + flip + ``Format`` is a single pass over the batch (used by ``flip_format``). A pure torch fallback
(:func:`random_hsv_torch`, the verified torch reference) runs where Triton or CUDA is unavailable.

Exactness notes:
    - BGR->HSV is integer arithmetic with OpenCV's ``sdiv``/``hdiv`` tables (``shift = 12``, ties r, g, b).
    - HSV->BGR is float32 with a fused multiply-add in the ``1 - s * f`` terms and a truncating store. The kernel is
      compiled with ``enable_fp_fusion=False`` so the compiler cannot contract any other multiply-add (for example
      ``h * 6/180 - floor(...)``); the two FMAs OpenCV uses are explicit ``tl.fma`` calls.
    - The float output uses a 256-entry table built with ``torch`` on the image's device, i.e. exactly the values of
      the trainer's ``img.float() / 255``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .contract import HSVParams

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = tl = None
    HAS_TRITON = False

__all__ = ("apply", "hsv_luts", "photometric", "random_hsv_torch", "sample_params")

_SHIFT = 12
# OpenCV hsv2rgb sector table: (b, g, r) indices into tab = [v, v(1-s), v(1-s f), v(1-s(1-f))] per sector 0..5
_SECTOR_DATA = ((1, 3, 0), (1, 0, 2), (3, 0, 1), (0, 2, 1), (0, 1, 3), (2, 1, 0))
# the same table packed 2 bits per sector, one int per output channel (b, g, r)
_PACKED = tuple(sum(_SECTOR_DATA[s][c] << (2 * s) for s in range(6)) for c in range(3))
_F32_6_180 = float(np.float32(6.0 / 180.0))  # exactly representable in float32, so any cast is exact
_F32_1_255 = float(np.float32(1.0 / 255.0))

_TABLES: dict[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _tables(device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """OpenCV's ``sdiv`` and ``hdiv`` int32 tables and the float32 ``i / 255`` table, cached per device."""
    key = str(device)
    if key not in _TABLES:
        i = torch.arange(256, dtype=torch.float64)
        sdiv = torch.zeros(256, dtype=torch.int32)
        hdiv = torch.zeros(256, dtype=torch.int32)
        sdiv[1:] = torch.round((255 << _SHIFT) / i[1:]).to(torch.int32)  # cvRound: half to even
        hdiv[1:] = torch.round((180 << _SHIFT) / (6.0 * i[1:])).to(torch.int32)
        # computed on the target device so it equals the trainer's ``img.float() / 255`` there bit for bit
        f32 = torch.arange(256, device=device).float() / 255
        _TABLES[key] = (sdiv.to(device), hdiv.to(device), f32)
    return _TABLES[key]


# Parameters ---------------------------------------------------------------------------------------------------------


def sample_params(n: int, gen: np.random.Generator, hgain: float = 0.015, sgain: float = 0.7, vgain: float = 0.4):
    """Draw ``n`` gain triples ``U(-1, 1)^3 * [hgain, sgain, vgain]`` (float64, as ``augment.py:1408``) on the host.

    Returns ``HSVParams(gains=(n, 3) float64 CPU tensor)``; move it with ``non_blocking=True`` or pass it to
    :func:`apply` directly (CPU gains are turned into lookup tables on the host with numpy, the exact Ultralytics code).
    """
    u = gen.uniform(-1.0, 1.0, (n, 3))
    gains = u * np.array([hgain, sgain, vgain], dtype=np.float64)
    return HSVParams(gains=torch.from_numpy(gains))


def _gains_of(params) -> torch.Tensor | np.ndarray:
    return getattr(params, "gains", params)


def hsv_luts(gains, device=None) -> torch.Tensor:
    """Per-image uint8 lookup tables ``(n, 3, 256)`` = (hue, saturation, value) as ``RandomHSV`` builds them.

    Args:
        gains: ``(n, 3)`` float64 applied gains (numpy, CPU or device tensor).
        device: Where the result goes. CPU gains are computed with numpy (Ultralytics' own expressions) and copied
            asynchronously from pinned memory; device gains are computed on the device with numpy's float ``%``
            semantics (``fmod`` then sign fix-up), so no host sync either way.
    """
    if isinstance(gains, torch.Tensor) and gains.device.type != "cpu":
        g = gains.to(torch.float64)
        x = torch.arange(256, dtype=torch.float64, device=g.device)
        a = x + g[:, 0:1] * 180
        m = torch.fmod(a, 180)
        m = torch.where(m < 0, m + 180, m)  # numpy float remainder for a positive divisor
        lut_h = m.to(torch.uint8)
        lut_s = torch.clamp(x * (g[:, 1:2] + 1), 0, 255).to(torch.uint8)
        lut_v = torch.clamp(x * (g[:, 2:3] + 1), 0, 255).to(torch.uint8)
        lut_s[:, 0] = 0
        out = torch.stack((lut_h, lut_s, lut_v), 1)
        return out if device is None else out.to(device, non_blocking=True)
    g = gains.numpy() if isinstance(gains, torch.Tensor) else np.asarray(gains, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64).reshape(-1, 3)
    x = np.arange(0, 256, dtype=np.float64)
    luts = np.empty((len(g), 3, 256), dtype=np.uint8)
    for i, r in enumerate(g):  # verbatim augment.py:1409-1414
        luts[i, 0] = ((x + r[0] * 180) % 180).astype(np.uint8)
        luts[i, 1] = np.clip(x * (r[1] + 1), 0, 255).astype(np.uint8)
        luts[i, 2] = np.clip(x * (r[2] + 1), 0, 255).astype(np.uint8)
        luts[i, 1, 0] = 0
    t = torch.from_numpy(luts)
    if device is not None and torch.device(device).type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t if device is None else t.to(device)


# Triton kernel ------------------------------------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _pick(i, t0, t1, t2, t3):
        return tl.where(i == 0, t0, tl.where(i == 1, t1, tl.where(i == 2, t2, t3)))

    @triton.jit
    def _photometric_kernel(
        src_ptr,
        dst_ptr,
        lut_ptr,
        flags_ptr,
        sdiv_ptr,
        hdiv_ptr,
        f32_ptr,
        H,
        W,
        s_b,
        s_c,
        s_y,
        s_x,
        d_b,
        d_c,
        d_y,
        d_x,
        DO_HSV: tl.constexpr,
        OUT_FLOAT: tl.constexpr,
        BLOCK: tl.constexpr,
        PACK_B: tl.constexpr,
        PACK_G: tl.constexpr,
        PACK_R: tl.constexpr,
        C6_180: tl.constexpr,
        C1_255: tl.constexpr,
    ):
        """One program = BLOCK output pixels of one image. flags[b] bit0 = lr flip, bit1 = ud flip, bit2 = reverse
        channel order on output (CPU ``Format`` without the BGR->RGB swap)."""
        b = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H * W
        y = offs // W
        x = offs - y * W
        flags = tl.load(flags_ptr + b)
        lr = (flags & 1) != 0
        ud = (flags & 2) != 0
        rev = (flags & 4) != 0
        sx = tl.where(lr, W - 1 - x, x)
        sy = tl.where(ud, H - 1 - y, y)
        src = src_ptr + b * s_b + sy * s_y + sx * s_x
        r = tl.load(src, mask=mask, other=0).to(tl.int32)  # channel 0 = R
        g = tl.load(src + s_c, mask=mask, other=0).to(tl.int32)
        bl = tl.load(src + 2 * s_c, mask=mask, other=0).to(tl.int32)
        if DO_HSV:
            # OpenCV RGB2HSV_b (hrange 180), integer arithmetic
            v = tl.maximum(tl.maximum(bl, g), r)
            vmin = tl.minimum(tl.minimum(bl, g), r)
            diff = v - vmin
            s = (diff * tl.load(sdiv_ptr + v) + (1 << 11)) >> 12
            h = tl.where(v == r, g - bl, tl.where(v == g, bl - r + 2 * diff, r - g + 4 * diff))
            h = (h * tl.load(hdiv_ptr + diff) + (1 << 11)) >> 12
            h = tl.where(h < 0, h + 180, h)
            lut = lut_ptr + b * 768
            h = tl.load(lut + h, mask=mask, other=0).to(tl.int32)
            s = tl.load(lut + 256 + s, mask=mask, other=0).to(tl.int32)
            v = tl.load(lut + 512 + v, mask=mask, other=0).to(tl.int32)
            # OpenCV 4.10 HSV2RGB_b: float32, FMA in the (1 - s*f) terms, truncating store
            hf = h.to(tl.float32) * C6_180
            sec = tl.floor(hf)
            fr = hf - sec
            sec_i = sec.to(tl.int32)
            sec_i = tl.where(sec_i >= 6, sec_i - 6, sec_i)
            sf = s.to(tl.float32) * C1_255
            vf = v.to(tl.float32) * C1_255
            t0 = vf
            t1 = vf * (1.0 - sf)
            t2 = vf * tl.fma(-sf, fr, 1.0)
            t3 = vf * tl.fma(-sf, 1.0 - fr, 1.0)
            ob = _pick((PACK_B >> (2 * sec_i)) & 3, t0, t1, t2, t3)
            og = _pick((PACK_G >> (2 * sec_i)) & 3, t0, t1, t2, t3)
            orr = _pick((PACK_R >> (2 * sec_i)) & 3, t0, t1, t2, t3)
            bl = tl.minimum(tl.maximum(tl.floor(ob * 255.0), 0.0), 255.0).to(tl.int32)
            g = tl.minimum(tl.maximum(tl.floor(og * 255.0), 0.0), 255.0).to(tl.int32)
            r = tl.minimum(tl.maximum(tl.floor(orr * 255.0), 0.0), 255.0).to(tl.int32)
        c0 = tl.where(rev, bl, r)
        c2 = tl.where(rev, r, bl)
        dst = dst_ptr + b * d_b + y * d_y + x * d_x
        if OUT_FLOAT:
            tl.store(dst, tl.load(f32_ptr + c0, mask=mask, other=0.0), mask=mask)
            tl.store(dst + d_c, tl.load(f32_ptr + g, mask=mask, other=0.0), mask=mask)
            tl.store(dst + 2 * d_c, tl.load(f32_ptr + c2, mask=mask, other=0.0), mask=mask)
        else:
            tl.store(dst, c0.to(tl.uint8), mask=mask)
            tl.store(dst + d_c, g.to(tl.uint8), mask=mask)
            tl.store(dst + 2 * d_c, c2.to(tl.uint8), mask=mask)


def _flags(n: int, device, lr=None, ud=None, rev=None) -> torch.Tensor:
    """Per-image int32 flag word for the kernel (bit0 lr, bit1 ud, bit2 reverse channels)."""
    f = torch.zeros(n, dtype=torch.int32, device=device)
    for bit, v in ((1, lr), (2, ud), (4, rev)):
        if v is None:
            continue
        v = torch.as_tensor(v)
        if v.device.type == "cpu" and torch.device(device).type == "cuda":
            v = v.pin_memory().to(device, non_blocking=True)
        f = f | (v.to(device=device, dtype=torch.int32).view(-1) * bit)
    return f


def photometric(
    img: torch.Tensor,
    luts: torch.Tensor | None = None,
    lr=None,
    ud=None,
    rev=None,
    out_float: bool = False,
    channels_last: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused per-pixel pass: optional HSV (``luts``), optional per-image flips and channel reversal, u8 or float32 out.

    Args:
        img: ``(B, 3, H, W)`` uint8 RGB (any strides) on CUDA.
        luts: ``(B, 3, 256)`` uint8 from :func:`hsv_luts`, or None to skip HSV.
        lr, ud, rev: ``(B,)`` bool per image (tensor, array or None = all False). CPU values are copied
            asynchronously, so no host sync.
        out_float: Write ``float32`` ``x / 255`` (the trainer's input) instead of uint8.
        channels_last: Allocate the output in ``torch.channels_last`` memory format.
        out: Preallocated output; may alias ``img`` only for an in-place HSV without flips.

    Returns:
        ``(B, 3, H, W)`` tensor; image ``b`` is ``HSV(img[b])`` mirrored per its flags.
    """
    if img.dtype != torch.uint8 or img.dim() != 4 or img.shape[1] != 3:
        raise ValueError(f"expected uint8 (B, 3, H, W), got {img.dtype} {tuple(img.shape)}")
    B, _, H, W = img.shape
    if out is None:
        mf = torch.channels_last if channels_last else torch.contiguous_format
        out = torch.empty(img.shape, dtype=torch.float32 if out_float else torch.uint8, device=img.device).to(
            memory_format=mf
        )
    if B == 0:
        return out
    if not (HAS_TRITON and img.is_cuda):
        return _photometric_torch(img, luts, lr, ud, rev, out_float, out)
    if out.data_ptr() == img.data_ptr() and (lr is not None or ud is not None):
        raise ValueError("in-place photometric pass is only valid without flips")
    sdiv, hdiv, f32 = _tables(img.device)
    flags = _flags(B, img.device, lr, ud, rev)
    lut = luts.contiguous() if luts is not None else sdiv  # dummy pointer when HSV is off
    block = 1024
    grid = (triton.cdiv(H * W, block), B)
    with torch.cuda.device(img.device):
        _photometric_kernel[grid](
            img,
            out,
            lut,
            flags,
            sdiv,
            hdiv,
            f32,
            H,
            W,
            *img.stride(),
            *out.stride(),
            DO_HSV=luts is not None,
            OUT_FLOAT=out.dtype == torch.float32,
            BLOCK=block,
            PACK_B=_PACKED[0],
            PACK_G=_PACKED[1],
            PACK_R=_PACKED[2],
            C6_180=_F32_6_180,
            C1_255=_F32_1_255,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def apply(img: torch.Tensor, params, inplace: bool = False) -> torch.Tensor:
    """``RandomHSV`` on a uint8 RGB batch ``(B, 3, H, W)`` with ``params.gains`` (or a gains tensor) ``(B, 3)``.

    Runs under autocast disabled; no host sync (CPU gains become LUTs on the host and are copied asynchronously).
    """
    with torch.autocast(img.device.type, enabled=False):
        luts = hsv_luts(_gains_of(params), img.device)
        return photometric(img, luts, out=img if inplace else None)


# Torch reference / fallback ---------------------------------------------------------------------------------------


def _bgr2hsv_u8(b, g, r):
    b, g, r = b.to(torch.int32), g.to(torch.int32), r.to(torch.int32)
    sdiv, hdiv, _ = _tables(b.device)
    v = torch.maximum(torch.maximum(b, g), r)
    vmin = torch.minimum(torch.minimum(b, g), r)
    diff = v - vmin
    s = (diff * sdiv[v.long()] + (1 << (_SHIFT - 1))) >> _SHIFT
    h = torch.where(v == r, g - b, torch.where(v == g, b - r + 2 * diff, r - g + 4 * diff))
    h = (h * hdiv[diff.long()] + (1 << (_SHIFT - 1))) >> _SHIFT
    h = torch.where(h < 0, h + 180, h)
    return h, s, v


def _fma32(a, b, c):
    """float32 fused multiply-add emulated in float64 (the product of two float32 values is exact in float64)."""
    return (a.to(torch.float64) * b.to(torch.float64) + c).to(torch.float32)


def _hsv2bgr_u8(h, s, v):
    f32 = torch.float32
    hf = h.to(f32) * torch.tensor(_F32_6_180, dtype=f32, device=h.device)
    sector = torch.floor(hf)
    fr = hf - sector
    sector = torch.remainder(sector, 6).to(torch.int64)
    sf = s.to(f32) * torch.tensor(_F32_1_255, dtype=f32, device=h.device)
    vf = v.to(f32) * torch.tensor(_F32_1_255, dtype=f32, device=h.device)
    one = torch.tensor(1.0, dtype=f32, device=h.device)
    tab = torch.stack((vf, vf * (one - sf), vf * _fma32(-sf, fr, 1.0), vf * _fma32(-sf, one - fr, 1.0)), 0)
    idx = torch.tensor(_SECTOR_DATA, device=h.device)[sector]
    out = []
    for c in range(3):
        x = torch.gather(tab, 0, idx[..., c].unsqueeze(0)).squeeze(0)
        out.append(
            torch.clamp(torch.floor(x * torch.tensor(255.0, dtype=f32, device=h.device)), 0, 255).to(torch.uint8)
        )
    return out  # b, g, r


def random_hsv_torch(img: torch.Tensor, luts: torch.Tensor) -> torch.Tensor:
    """Pure torch RandomHSV of a uint8 RGB ``(B, 3, H, W)`` batch with ``(B, 3, 256)`` LUTs (any device)."""
    luts = luts.to(img.device).long()
    r, g, b = img[:, 0], img[:, 1], img[:, 2]
    h, s, v = _bgr2hsv_u8(b, g, r)
    bi = torch.arange(img.shape[0], device=img.device).view(-1, 1, 1)
    h, s, v = luts[bi, 0, h.long()], luts[bi, 1, s.long()], luts[bi, 2, v.long()]
    b, g, r = _hsv2bgr_u8(h, s, v)
    return torch.stack((r, g, b), 1)


def _photometric_torch(img, luts, lr, ud, rev, out_float, out):
    """Torch fallback of :func:`photometric` (CPU tests and machines without Triton)."""
    x = random_hsv_torch(img, luts) if luts is not None else img
    B = img.shape[0]
    dev = img.device
    for v, dim in ((lr, 3), (ud, 2)):
        if v is not None:
            m = torch.as_tensor(v, device=dev).view(B, 1, 1, 1).bool()
            x = torch.where(m, x.flip(dim), x)
    if rev is not None:
        m = torch.as_tensor(rev, device=dev).view(B, 1, 1, 1).bool()
        x = torch.where(m, x.flip(1), x)
    if out.dtype == torch.float32:
        x = _tables(dev)[2][x.long()]
    out.copy_(x)
    return out
