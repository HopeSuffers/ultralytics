# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""The harness itself, on synthetic data (no dataset needed).

Covers conversions, the RNG tape, statistics and the registry, and that deliberately broken implementations are caught.
"""

from __future__ import annotations

import numpy as np
import pytest

from . import reference as ref
from .adapters.cpu_ref import CpuReference, _as_tensor_sample
from .cases import mosaic_border
from .compare import assert_ok, compare_distributions, compare_samples, ks_2samp
from .params import MixUpParams, PipelineParams
from .registry import StageImpl, available, get_impl, implements
from .rng_tape import TapeError, tape
from .samples import Sample

SZ = 256


def synthetic(seed: int, n_boxes: int = 6, size: int = SZ) -> Sample:
    """Textured image with filled boxes, labels in the dataset's normalized ``xywh`` form."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.stack([(xx * 255 / size), (yy * 255 / size), ((xx + yy) * 127 / size)], -1)
    img = (img + rng.normal(0, 12, img.shape)).clip(0, 255).astype(np.uint8)
    boxes = []
    for _ in range(n_boxes):
        w, h = rng.uniform(0.04, 0.12, 2)
        cx, cy = rng.uniform(0.1, 0.9, 2)
        boxes.append([cx, cy, w, h])
        x1, y1 = int((cx - w / 2) * size), int((cy - h / 2) * size)
        img[y1 : y1 + int(h * size), x1 : x1 + int(w * size)] = rng.integers(0, 255, 3)
    return Sample(
        img=img,
        bboxes=np.array(boxes, np.float32).reshape(-1, 4),
        cls=rng.integers(0, 2, (n_boxes, 1)).astype(np.float32),
        bbox_format="xywh",
        normalized=True,
        ori_shape=(size, size),
    )


@pytest.fixture(scope="module")
def syn():
    return [synthetic(i) for i in range(4)]


@pytest.fixture(scope="module")
def syn_hyp():
    from . import config

    return config.hyp()


def test_canonical_roundtrip(syn):
    s = syn[0].canonical()
    t = _as_tensor_sample(s, "cpu").canonical()
    np.testing.assert_array_equal(s.img, t.img)
    np.testing.assert_allclose(s.bboxes, t.bboxes, atol=1e-3)
    np.testing.assert_array_equal(s.cls, t.cls)


def test_ks():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    assert ks_2samp(a, b)[1] > 0.01
    assert ks_2samp(a, b + 0.5)[1] < 1e-6


def test_tape_record_replay(syn, syn_hyp):
    p, out = ref.capture_perspective(syn[0], syn_hyp, (0, 0), 3)
    np.testing.assert_array_equal(ref.perspective_ref(syn[0], p).img, out.img)
    from ultralytics.data import augment

    from .rng_tape import Tape

    with pytest.raises(TapeError), tape("replay", Tape()):
        augment.random.uniform(0, 1)  # nothing recorded: the draw must fail, not fall back to real randomness
    with pytest.raises(TapeError), tape("replay", ref.stage_tape(p)):
        pass  # recorded draws left unconsumed
    assert augment.random.__name__ == "random"  # patch undone


def test_pipeline_params_roundtrip(syn, syn_hyp):
    from .cases import _with

    for h in (syn_hyp, _with(syn_hyp, mixup=1.0), _with(syn_hyp, mosaic=0.0, mixup=0.0)):
        for seed in range(4):
            params, out = ref.capture_pipeline(syn, seed % 4, h, SZ, seed)
            assert PipelineParams.from_tape(params.to_tape(), params.main.base, h, SZ) == params
            again = ref.pipeline_ref(syn, params, h, SZ)
            np.testing.assert_array_equal(np.asarray(again.img), np.asarray(out.img))


def test_registry():
    assert {"cpu_ref", "cpu_ref_tensor"} <= set(available())
    impl = get_impl("cpu_ref")
    assert implements(impl, "pipeline") and not implements(StageImpl(), "pipeline")
    with pytest.raises(KeyError):
        get_impl("no_such_impl")


# Broken implementations must be caught ---------------------------------------------------------------------------


class _ShiftBoxes(CpuReference):
    def perspective(self, samples, params):
        outs = super().perspective(samples, params)
        for o in outs:
            o.bboxes = o.bboxes + 0.5
        return outs


class _DropBox(CpuReference):
    def mosaic4(self, groups, params, imgsz):
        outs = super().mosaic4(groups, params, imgsz)
        for o in outs:
            o.bboxes, o.cls = o.bboxes[:-1], o.cls[:-1]
        return outs


class _Brighter(CpuReference):
    def hsv(self, samples, params):
        outs = super().hsv(samples, params)
        for o in outs:
            o.img = np.clip(o.img.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        return outs


class _FixedRatio(CpuReference):
    def mixup(self, pairs, params):
        return super().mixup(pairs, [MixUpParams(r=0.5) for _ in params])


class _WrongFill(CpuReference):
    def mosaic4(self, groups, params, imgsz):
        outs = super().mosaic4(groups, params, imgsz)
        for o in outs:
            o.img = np.where(o.img == 114, 0, o.img).astype(np.uint8)
        return outs


def test_broken_implementations_fail(syn, syn_hyp):
    g = syn
    mp, mref = ref.capture_mosaic4(g, SZ, 0)
    pp, pref = ref.capture_perspective(mref, syn_hyp, mosaic_border(SZ), 1)
    hp, href = ref.capture_hsv(syn[0], syn_hyp, 2)

    good = CpuReference()
    assert_ok(compare_samples(mref, good.mosaic4([g], [mp], SZ)[0], "mosaic4"))
    assert_ok(compare_samples(pref, good.perspective([mref], [pp])[0], "perspective"))

    assert not compare_samples(pref, _ShiftBoxes().perspective([mref], [pp])[0], "perspective").ok
    assert not compare_samples(mref, _DropBox().mosaic4([g], [mp], SZ)[0], "mosaic4").ok
    assert not compare_samples(mref, _WrongFill().mosaic4([g], [mp], SZ)[0], "mosaic4").ok
    assert not compare_samples(href, _Brighter().hsv([syn[0]], [hp])[0], "hsv").ok

    pair = (pref, ref.capture_perspective(mref, syn_hyp, mosaic_border(SZ), 9)[1])
    r = MixUpParams(r=0.3)
    assert not compare_samples(ref.mixup_ref(pair, r), _FixedRatio().mixup([pair], [r])[0], "mixup").ok


def test_statistics_catch_a_shifted_distribution(syn, syn_hyp):
    """Halving the scale range is visible in box sizes with enough samples."""
    from .cases import _with

    border = mosaic_border(SZ)
    m = [ref.capture_mosaic4(syn, SZ, i)[1] for i in range(4)]
    a = [ref.capture_perspective(m[i % 4], syn_hyp, border, 100 + i)[1] for i in range(200)]
    b = [ref.capture_perspective(m[i % 4], syn_hyp, border, 900 + i)[1] for i in range(200)]
    narrow = _with(syn_hyp, scale=0.1)
    c = [ref.capture_perspective(m[i % 4], narrow, border, 500 + i)[1] for i in range(200)]
    assert_ok(compare_distributions(a, b, "same"))
    assert not compare_distributions(a, c, "narrow").ok
