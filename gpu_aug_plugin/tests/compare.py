# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Comparisons between a reference output and a candidate output, with per-stage tolerances.

Matched mode (same parameters on both sides) checks shape/dtype/range, box count, box coordinates and pixel
statistics. Statistical mode (each side drew its own parameters) compares distributions of per-output features with a
two-sample Kolmogorov-Smirnov test. Every check returns a report listing all failures instead of stopping at the
first, so one run shows everything that is off.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .samples import Formatted, Sample


@dataclass(frozen=True)
class Tolerance:
    """Allowed difference between reference and candidate for one stage (None: not checked).

    Attributes:
        box_atol: Max absolute difference per box coordinate, pixels.
        count_slack: Extra box-count difference allowed beyond boxes the harness proves borderline.
        min_equal: Min fraction of image values (pixels x channels) that must be identical.
        mean_abs: Max mean absolute pixel difference (0-255 levels) over the whole image.
        p999_abs: Max 99.9th percentile of the absolute pixel difference.
        max_abs: Max absolute pixel difference anywhere.
        channel_mean: Max |mean signed difference| of any channel, i.e. difference of channel means, levels.
        channel_mean_abs: Max mean absolute difference of any single channel, levels.
        channel_std: Max difference of any per-channel standard deviation, levels.
        min_psnr: Min PSNR in dB (identical images count as infinite).
    """

    box_atol: float = 1e-3
    count_slack: int = 0
    min_equal: float | None = 1.0
    mean_abs: float | None = 0.0
    p999_abs: float | None = 0.0
    max_abs: float | None = 0.0
    channel_mean: float | None = 0.0
    channel_mean_abs: float | None = None
    channel_std: float | None = 0.0
    min_psnr: float | None = None


EXACT = Tolerance()

# Budgets: every pixel stage can be bit-exact on the GPU given
# identical inputs and parameters (warp with 1/32 px source rounding, float64 mixup blend, OpenCV-exact uint8 HSV), so
# the level-0 budget is "values equal on >= 99.99 % and max |diff| <= 1 (target 100 % / 0), boxes within 1e-2 px, box
# counts identical". JPEG decode cannot be exact (nvJPEG vs libjpeg-turbo): level-1 budget per channel mean |diff| <= 1.0,
# |mean signed diff| <= 0.25, PSNR >= 40 dB. Loosening a budget needs a measured reason in the PR that does it.
# Run-time override: GPU_AUG_TOLERANCES='{"perspective": {"max_abs": 2}}'.
_L0 = Tolerance(
    box_atol=1e-2, min_equal=0.9999, mean_abs=1e-3, p999_abs=0, max_abs=1, channel_mean=0.01, channel_std=0.01
)
DEFAULT_TOLERANCES: dict[str, Tolerance] = {
    "decode": Tolerance(
        box_atol=0,
        min_equal=None,
        mean_abs=1.0,
        p999_abs=None,
        max_abs=None,
        channel_mean=0.25,
        channel_mean_abs=1.0,
        channel_std=None,
        min_psnr=40.0,
    ),
    # LetterBox is a no-op for the 2048 training images; its resize branch (OpenCV INTER_LINEAR) is not on the GPU path
    "letterbox": Tolerance(
        box_atol=1e-2, min_equal=None, mean_abs=0.6, p999_abs=8, max_abs=None, channel_mean=0.3, channel_std=0.3
    ),
    "mosaic4": Tolerance(box_atol=1e-2),
    "perspective": _L0,
    "mixup": _L0,
    "hsv": _L0,
    "flip": Tolerance(box_atol=1e-2),
    "format": Tolerance(box_atol=1e-2),
    # end to end: a rare +-1 from the warp can be amplified by the HSV gains, hence no max_abs
    "pipeline": Tolerance(
        box_atol=1e-2, min_equal=0.9999, mean_abs=1e-2, p999_abs=0, max_abs=None, channel_mean=0.01, channel_std=0.01
    ),
}


def tolerance(stage: str) -> Tolerance:
    """Tolerance for ``stage``, with ``GPU_AUG_TOLERANCES`` JSON overrides applied."""
    tol = DEFAULT_TOLERANCES.get(stage, EXACT)
    raw = os.environ.get("GPU_AUG_TOLERANCES", "").strip()
    if raw:
        overrides = json.loads(raw).get(stage, {})
        tol = Tolerance(**{**tol.__dict__, **overrides})
    return tol


@dataclass
class Report:
    """Outcome of one comparison: metrics measured and the failures found."""

    name: str
    failures: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    def merge(self, other: Report, prefix: str = "") -> None:
        self.failures += [f"{prefix}{f}" for f in other.failures]
        self.metrics.update({f"{prefix}{k}": v for k, v in other.metrics.items()})

    def __str__(self) -> str:
        head = f"{self.name}: {'OK' if self.ok else 'FAIL'}"
        metrics = ", ".join(f"{k}={_fmt(v)}" for k, v in self.metrics.items())
        lines = [head, f"  metrics: {metrics}"] + [f"  - {f}" for f in self.failures]
        return "\n".join(lines)


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def assert_ok(reports: list[Report] | Report) -> None:
    """Raise ``AssertionError`` listing every failing report."""
    reports = [reports] if isinstance(reports, Report) else reports
    bad = [r for r in reports if not r.ok]
    assert not bad, "\n".join(str(r) for r in bad)


# Images ---------------------------------------------------------------------------------------------------------


def _channel_stats(img: np.ndarray, chan_axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation (OpenCV, fast on 4096x4096 mosaics)."""
    import cv2

    planes = [img[c] for c in range(img.shape[0])] if chan_axis == 0 else [img[..., c] for c in range(img.shape[-1])]
    stats = [cv2.meanStdDev(np.ascontiguousarray(p)) for p in planes]
    return np.array([m[0][0][0] for m in stats]), np.array([m[1][0][0] for m in stats])


def compare_images(ref: np.ndarray, cand: np.ndarray, tol: Tolerance, name: str = "image") -> Report:
    """Compare two uint8 images of identical layout (HWC or CHW): dtype, shape, pixel statistics.

    The absolute difference is summarized from its exact 256-bin histogram: mean, 99.9th percentile (nearest rank),
    maximum; per-channel means and standard deviations are compared as well.
    """
    rep = Report(name)
    if cand.dtype != np.uint8:
        rep.fail(f"dtype {cand.dtype}, expected uint8")
        cand = np.clip(cand, 0, 255).astype(np.uint8)
    if ref.shape != cand.shape:
        rep.fail(f"shape {cand.shape}, expected {ref.shape}")
        return rep
    if ref.size == 0:
        return rep
    diff = np.abs(ref.astype(np.int16) - cand.astype(np.int16)).astype(np.uint8)
    hist = np.bincount(diff.ravel(), minlength=256).astype(np.float64)
    n = hist.sum()
    levels = np.arange(256)
    mean_abs = float((hist * levels).sum() / n)
    p999 = float(np.searchsorted(np.cumsum(hist), 0.999 * n))
    max_abs = int(levels[hist > 0].max())
    equal = float(hist[0] / n)
    mse = float((hist * levels.astype(np.float64) ** 2).sum() / n)
    psnr = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)
    chan_axis = 0 if ref.ndim == 3 and ref.shape[0] in (1, 3) and ref.shape[-1] not in (1, 3) else -1
    if ref.ndim == 2:
        ref, cand, diff, chan_axis = ref[..., None], cand[..., None], diff[..., None], -1
    rm, rs = _channel_stats(ref, chan_axis)
    cm_, cs_ = _channel_stats(cand, chan_axis)
    dm, _ = _channel_stats(diff, chan_axis)
    cm, cs, cma = float(np.abs(rm - cm_).max()), float(np.abs(rs - cs_).max()), float(dm.max())
    rep.metrics.update(
        equal=equal,
        mean_abs=mean_abs,
        p999_abs=p999,
        max_abs=max_abs,
        psnr=psnr,
        channel_mean=cm,
        channel_mean_abs=cma,
        channel_std=cs,
    )
    checks = [
        ("min_equal", equal, "fraction of equal values", lambda v, t: v >= t),
        ("mean_abs", mean_abs, "mean |diff|", lambda v, t: v <= t),
        ("p999_abs", p999, "p99.9 |diff|", lambda v, t: v <= t),
        ("max_abs", max_abs, "max |diff|", lambda v, t: v <= t),
        ("channel_mean", cm, "per-channel mean signed diff", lambda v, t: v <= t),
        ("channel_mean_abs", cma, "per-channel mean |diff|", lambda v, t: v <= t),
        ("channel_std", cs, "per-channel std diff", lambda v, t: v <= t),
        ("min_psnr", psnr, "PSNR dB", lambda v, t: v >= t),
    ]
    for key, value, what, ok in checks:
        limit = getattr(tol, key)
        if limit is not None and not ok(value, limit):
            rep.fail(f"{what} {value:.6g} violates {key}={limit}")
    return rep


# Boxes ----------------------------------------------------------------------------------------------------------


def match_boxes(ref_b: np.ndarray, ref_c: np.ndarray, cand_b: np.ndarray, cand_c: np.ndarray) -> list[tuple[int, int]]:
    """Pair reference and candidate boxes: in order when that pairing is consistent, else greedy nearest same-class."""
    n, m = len(ref_b), len(cand_b)
    if n == m and n and (ref_c.ravel() == cand_c.ravel()).all():
        return [(i, i) for i in range(n)]
    if not n or not m:
        return []
    dist = np.abs(ref_b[:, None, :] - cand_b[None, :, :]).max(-1)
    dist[ref_c.reshape(-1, 1) != cand_c.reshape(1, -1)] = np.inf
    pairs, used_r, used_c = [], set(), set()
    for flat in np.argsort(dist, axis=None):
        i, j = divmod(int(flat), m)
        if not np.isfinite(dist[i, j]):
            break
        if i in used_r or j in used_c:
            continue
        pairs.append((i, j))
        used_r.add(i)
        used_c.add(j)
    return sorted(pairs)


def compare_boxes(
    ref: Sample,
    cand: Sample,
    tol: Tolerance,
    borderline: int = 0,
    name: str = "boxes",
) -> Report:
    """Compare boxes of two canonical samples: count (with ``borderline`` + slack allowance), classes, coordinates.

    Args:
        ref: Canonical reference sample.
        cand: Canonical candidate sample.
        tol: Stage tolerance.
        borderline: Number of reference boxes proven to sit on a filter threshold (may legitimately flip).
        name: Report name.
    """
    rep = Report(name)
    rb, cb = ref.bboxes.reshape(-1, 4), cand.bboxes.reshape(-1, 4)
    rc, cc = ref.cls.reshape(-1), cand.cls.reshape(-1)
    allowed = borderline + tol.count_slack
    rep.metrics.update(n_ref=len(rb), n_cand=len(cb))
    if len(cb) != len(cc):
        rep.fail(f"{len(cb)} boxes but {len(cc)} classes")
        return rep
    if not np.isfinite(cb).all():
        rep.fail("non-finite box coordinates")
        return rep
    pairs = match_boxes(rb, rc, cb, cc)
    unmatched_ref, unmatched_cand = len(rb) - len(pairs), len(cb) - len(pairs)
    if abs(len(rb) - len(cb)) > allowed or max(unmatched_ref, unmatched_cand) > allowed:
        rep.fail(
            f"box count {len(cb)} vs reference {len(rb)} (unmatched ref {unmatched_ref}, cand {unmatched_cand}, "
            f"allowed {allowed})"
        )
    if pairs:
        i, j = np.array(pairs).T
        err = np.abs(rb[i] - cb[j])
        worst = float(err.max())
        rep.metrics["box_max_err"] = worst
        bad = err.max(1) > tol.box_atol
        if bad.any():
            k = int(np.argmax(err.max(1)))
            rep.fail(
                f"{int(bad.sum())} boxes off by more than {tol.box_atol}px (worst {worst:.4f}px: ref {rb[i[k]]} vs "
                f"cand {cb[j[k]]})"
            )
    h, w = cand.hw
    if len(cb) and (
        (cb[:, [0, 2]] < -tol.box_atol).any()
        or (cb[:, [1, 3]] < -tol.box_atol).any()
        or (cb[:, [0, 2]] > w + tol.box_atol).any()
        or (cb[:, [1, 3]] > h + tol.box_atol).any()
    ):
        rep.fail("candidate boxes extend outside the image")
    return rep


def compare_samples(
    ref: Sample, cand: Sample, stage: str, borderline: int = 0, check_boxes: bool = True, name: str | None = None
) -> Report:
    """Full matched comparison of two ``Sample`` outputs of ``stage``."""
    tol = tolerance(stage)
    r, c = ref.canonical(), cand.canonical()
    rep = Report(name or stage)
    rep.merge(compare_images(r.img, c.img, tol), "img.")
    if check_boxes:
        rep.merge(compare_boxes(r, c, tol, borderline), "box.")
    return rep


def compare_formatted(ref: Formatted, cand: Formatted, stage: str = "pipeline", borderline: int = 0) -> Report:
    """Matched comparison of ``Format`` outputs (image in CHW, boxes compared in pixels)."""
    tol = tolerance(stage)
    rc, cc = ref.canonical(), cand.canonical()
    rep = Report(stage)
    raw = np.asarray(cand.img.detach().cpu() if hasattr(cand.img, "detach") else cand.img)
    if np.issubdtype(raw.dtype, np.floating) and raw.size and (raw.min() < 0 or raw.max() > 1):
        rep.fail(f"float image outside [0, 1]: [{raw.min()}, {raw.max()}]")
    rep.merge(compare_images(rc.img, cc.img, tol), "img.")
    if rc.img.shape == cc.img.shape:
        rep.merge(compare_boxes(ref.as_pixel_sample(), cand.as_pixel_sample(), tol, borderline), "box.")
    return rep


# Statistical mode -----------------------------------------------------------------------------------------------


def ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value (no SciPy needed)."""
    a, b = np.sort(np.asarray(a, np.float64)), np.sort(np.asarray(b, np.float64))
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0, 1.0
    allv = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, allv, "right") / n - np.searchsorted(b, allv, "right") / m)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-3:
        return d, 1.0
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def sample_features(s: Sample) -> dict[str, float]:
    """Per-output features of the statistical comparison, one value per output.

    Box features are per-image aggregates (median size, mean centre), never pooled per box: boxes of one output share
    its scale and placement, so pooling them would violate the KS test's independence assumption.
    """
    import cv2

    c = s.canonical()
    h, w = c.hw
    img = c.img
    means, stds = _channel_stats(img, -1)
    feats = {
        "n_boxes": float(len(c.bboxes)),
        "std": float(np.sqrt(np.mean(stds**2 + means**2) - np.mean(means) ** 2)),
    }
    if img.shape[-1] == 3:
        feats["pad_fraction"] = cv2.countNonZero(cv2.inRange(img, (114, 114, 114), (114, 114, 114))) / (h * w)
        for k, name in enumerate("bgr"):
            feats[f"mean_{name}"] = float(means[k])
    b = c.bboxes
    if len(b):
        feats.update(
            box_w_median=float(np.median(b[:, 2] - b[:, 0]) / w),
            box_h_median=float(np.median(b[:, 3] - b[:, 1]) / h),
            box_cx_mean=float(((b[:, 0] + b[:, 2]) / 2).mean() / w),
            box_cy_mean=float(((b[:, 1] + b[:, 3]) / 2).mean() / h),
        )
    return feats


def pool_features(samples: list[Sample]) -> dict[str, np.ndarray]:
    """Collect ``sample_features`` over many outputs into one array per feature."""
    out: dict[str, list] = {}
    for s in samples:
        for k, v in sample_features(s).items():
            out.setdefault(k, []).append(v)
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def compare_distributions(
    ref: list[Sample],
    cand: list[Sample],
    name: str,
    alpha: float | None = None,
    skip: tuple[str, ...] = (),
    min_values: int = 8,
) -> Report:
    """KS-test every feature of ``ref`` vs ``cand``; fail features with p < ``alpha`` (env ``GPU_AUG_STAT_ALPHA``).

    Features with fewer than ``min_values`` values on either side, or constant on both sides, are not tested.
    """
    alpha = float(os.environ.get("GPU_AUG_STAT_ALPHA", "1e-3")) if alpha is None else alpha
    rep = Report(name)
    fr, fc = pool_features(ref), pool_features(cand)
    for key in sorted(fr):
        if key in skip:
            continue
        a, b = fr[key], fc.get(key, np.zeros(0))
        if len(a) < min_values or len(b) < min_values:
            continue
        if np.ptp(a) == 0 and np.ptp(b) == 0:
            if a[0] != b[0]:
                rep.fail(f"{key}: constant {a[0]} vs {b[0]}")
            continue
        d, p = ks_2samp(a, b)
        rep.metrics[f"{key}.p"] = p
        rep.metrics[f"{key}.mean"] = f"{a.mean():.4g}/{b.mean():.4g}"
        if p < alpha:
            rep.fail(f"{key}: KS D={d:.3f} p={p:.2e} < {alpha} (ref mean {a.mean():.4g}, cand mean {b.mean():.4g})")
    return rep
