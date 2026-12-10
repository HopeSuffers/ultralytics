# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Shared data contract of the GPU training augmentation stages.

Conventions every stage follows:

- Images are ``torch.uint8``, NCHW, **RGB**, contiguous, on the rank's device between all stages. Each stage returns
  exactly the uint8 values the CPU pipeline holds at that point (warp round-half-up, mixup floor, HSV truncation). Only
  the final step converts to float32 ``/ 255``.
- Boxes travel as one packed ``Boxes`` struct per stage call: ``xyxy`` absolute pixels in the frame of that stage's
  output image, ``cls``, ``owner`` (row of the image a box belongs to) and ``valid``. Stages update ``xyxy`` and AND into
  ``valid``; compaction (boolean indexing, one host sync) happens once at the end. Box order: per mosaic tile 0..3, then
  the MixUp partner's boxes (the CPU order).
- Matrices are 3x3 float32 forward maps built exactly as Ultralytics does (float32, left-associative product); the
  sampling grid uses the inverse in float64. The same matrix maps pixels and box corners.
- The whole pipeline runs under ``torch.autocast("cuda", enabled=False)``: box math float32, grid math float64, MixUp
  blend float64, HSV as in ``hsv.random_hsv_torch``.
- Parameters are drawn on the host with a per-rank generator (never the global CUDA RNG) and moved with
  ``non_blocking=True``. No host syncs inside stages; shapes are static for a fixed batch size.

Shapes: ``B`` main images per rank batch, ``Mx`` MixUp partners, ``V = B + Mx`` virtual samples (mains + partners),
``N`` boxes.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

FILL = 114  # constant border / canvas fill value (Mosaic canvas, RandomPerspective borderValue, LetterBox padding)


@dataclass
class Boxes:
    """Packed boxes of a batch of images.

    Attributes:
        xyxy (Tensor): float32 (N, 4) absolute pixels in the frame of the current stage's output image.
        cls (Tensor): float32 (N,) class ids.
        owner (Tensor): int64 (N,) row of the image each box belongs to.
        valid (Tensor): bool (N,) False once a stage dropped the box (clip to zero area, ``box_candidates``).
    """

    xyxy: Tensor
    cls: Tensor
    owner: Tensor
    valid: Tensor


@dataclass
class MosaicParams:
    """Mosaic4 parameters per virtual sample.

    Attributes:
        slots (Tensor): int64 (V, 4) ring-buffer slots ``[main, p1, p2, p3]`` in tile order 0..3.
        center (Tensor): int64 (V, 2) mosaic centre ``(yc, xc)`` in ``[imgsz / 2, 3 * imgsz / 2)``.
    """

    slots: Tensor
    center: Tensor


@dataclass
class PerspectiveParams:
    """RandomPerspective parameters per virtual sample.

    Attributes:
        draws (Tensor): float64 (V, 8) ``px, py, a_deg, sc, shx_deg, shy_deg, tx_frac, ty_frac``.
        M (Tensor): float32 (V, 3, 3) forward matrix built from ``draws`` as Ultralytics does (depends on the source size).
        sc (Tensor): float32 (V,) scale, used by the ``box_candidates`` filter.
    """

    draws: Tensor
    M: Tensor
    sc: Tensor


@dataclass
class MixupParams:
    """MixUp parameters per partner.

    Attributes:
        owner (Tensor): int64 (Mx,) main row each partner is blended into.
        r (Tensor): float64 (Mx,) blend ratio ~ Beta(32, 32); ``img = floor(main * r + partner * (1 - r))``.
    """

    owner: Tensor
    r: Tensor


@dataclass
class HSVParams:
    """RandomHSV parameters per main image.

    Attributes:
        gains (Tensor): float64 (B, 3) ``U(-1, 1) * [hgain, sgain, vgain]``.
    """

    gains: Tensor


@dataclass
class FlipParams:
    """RandomFlip parameters per main image.

    Attributes:
        lr (Tensor): bool (B,) horizontal flip ~ Bernoulli(fliplr).
    """

    lr: Tensor
