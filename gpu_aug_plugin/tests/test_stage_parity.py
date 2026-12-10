# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Matched-parameter parity per stage: the implementation gets the CPU's exact draws and must reproduce its output.

Each test runs all cases of one stage in one batch call and reports every failing case, with metrics, at once.
"""

from __future__ import annotations

import numpy as np

from .cases import need, run
from .compare import Report, assert_ok, compare_formatted, compare_images, compare_samples, tolerance


def _check(cases, outs, stage, check_boxes=True):
    assert len(outs) == len(cases), f"{stage}: {len(outs)} outputs for {len(cases)} inputs"
    reports = [
        compare_samples(c.ref, o, stage, borderline=c.borderline, check_boxes=check_boxes, name=f"{stage}[{c.id}]")
        for c, o in zip(cases, outs)
    ]
    assert_ok(reports)


def test_decode(impl, stage_cases):
    """JPEG decode on the GPU vs OpenCV (what ``load_image`` uses); image only."""
    need(impl, "decode")
    cases = stage_cases("decode")
    outs = run(impl, "decode", [c.inputs for c in cases])
    _check(cases, outs, "decode", check_boxes=False)


def test_letterbox(impl, stage_cases):
    """``LetterBox`` (pre-transform when mosaic is off, i.e. the close_mosaic epochs)."""
    need(impl, "letterbox")
    cases = stage_cases("letterbox")
    by_args = {}
    for c in cases:
        by_args.setdefault(c.params, []).append(c)
    for (shape, scaleup), group in by_args.items():
        _check(group, run(impl, "letterbox", [c.inputs for c in group], shape, scaleup), "letterbox")


def test_mosaic4(impl, stage_cases, imgsz):
    """2x2 mosaic: tile placement, 114 fill, box shift, clip and zero-area removal."""
    need(impl, "mosaic4")
    cases = stage_cases("mosaic4")
    _check(cases, run(impl, "mosaic4", [c.inputs for c in cases], [c.params for c in cases], imgsz), "mosaic4")


def test_perspective(impl, stage_cases):
    """Random perspective warp: pixels, box transform, clip, and the ``box_candidates`` filter (counts)."""
    need(impl, "perspective")
    cases = stage_cases("perspective")
    _check(cases, run(impl, "perspective", [c.inputs for c in cases], [c.params for c in cases]), "perspective")


def test_mixup(impl, stage_cases):
    """MixUp blend (uint8 truncation) and box concatenation order."""
    need(impl, "mixup")
    cases = stage_cases("mixup")
    _check(cases, run(impl, "mixup", [c.inputs for c in cases], [c.params for c in cases]), "mixup")


def test_hsv(impl, stage_cases):
    """HSV gains, including range extremes and hue wrap-around; boxes must pass through unchanged."""
    need(impl, "hsv")
    cases = stage_cases("hsv")
    _check(cases, run(impl, "hsv", [c.inputs for c in cases], [c.params for c in cases]), "hsv")


def test_flip(impl, stage_cases):
    """Vertical and horizontal flips, all four combinations."""
    need(impl, "flip")
    cases = stage_cases("flip")
    _check(cases, run(impl, "flip", [c.inputs for c in cases], [c.params for c in cases]), "flip")


def test_format(impl, stage_cases):
    """``Format``: CHW layout, channel order, normalized ``xywh`` boxes, ``cls`` shape, dtype."""
    need(impl, "format")
    cases = stage_cases("format")
    outs = run(impl, "format", [c.inputs for c in cases], [c.params for c in cases])
    assert len(outs) == len(cases)
    reports = []
    for c, o in zip(cases, outs):
        rep = compare_formatted(c.ref, o, "format")
        rep.name = f"format[{c.id}]"
        reports.append(rep)
    assert_ok(reports)


def test_tolerances_are_sane():
    """Exact stages stay exact: data-movement stages must not quietly gain a pixel budget."""
    for stage in ("mosaic4", "flip", "format"):
        tol = tolerance(stage)
        rep = Report(stage)
        if tol.mean_abs or tol.p999_abs or tol.max_abs:
            rep.fail(f"{stage} has a pixel tolerance {tol}; it is pure data movement")
        assert_ok(rep)
    assert compare_images(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8), tolerance("mosaic4")).ok
