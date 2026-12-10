# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""The CPU reference itself: injecting decoded parameters must reproduce Ultralytics' seeded output bit for bit.

If these fail, the parameter objects no longer describe what Ultralytics draws (for example after an upstream change
to ``ultralytics/data/augment.py``), and every parity result would be meaningless.
"""

from __future__ import annotations

import numpy as np
import pytest

from . import reference as ref
from .cases import _with, mosaic_border, mosaic_groups
from .params import PipelineParams
from .rng_tape import TapeError, tape


def _same_sample(a, b):
    a, b = a.canonical(), b.canonical()
    np.testing.assert_array_equal(a.img, b.img)
    np.testing.assert_array_equal(a.bboxes, b.bboxes)
    np.testing.assert_array_equal(a.cls, b.cls)


def _same_formatted(a, b):
    a, b = a.canonical(), b.canonical()
    np.testing.assert_array_equal(a.img, b.img)
    np.testing.assert_array_equal(a.bboxes, b.bboxes)
    np.testing.assert_array_equal(a.cls, b.cls)


def test_stage_replay_reproduces_capture(samples, hyp, imgsz):
    g = mosaic_groups(samples)[0]
    p, out = ref.capture_mosaic4(g, imgsz, 1)
    _same_sample(out, ref.mosaic4_ref(g, p, imgsz))

    p2, out2 = ref.capture_perspective(out, hyp, mosaic_border(imgsz), 2)
    _same_sample(out2, ref.perspective_ref(out, p2))

    p3, out3 = ref.capture_mixup((out2, out2), 3)
    _same_sample(out3, ref.mixup_ref((out2, out2), p3))

    p4, out4 = ref.capture_hsv(samples[0], hyp, 4)
    _same_sample(out4, ref.hsv_ref(samples[0], p4))

    for s in range(4):
        p5, out5 = ref.capture_flip(samples[0], hyp, s)
        _same_sample(out5, ref.flip_ref(samples[0], p5))


def test_perspective_matrix_matches_ultralytics(samples, hyp, imgsz):
    """``PerspectiveParams.matrix`` equals the M that ``RandomPerspective.affine_transform`` builds."""
    from ultralytics.data.augment import RandomPerspective

    from .params import stage_tape

    m = ref.capture_mosaic4(mosaic_groups(samples)[0], imgsz, 5)[1]
    p, _ = ref.capture_perspective(m, hyp, mosaic_border(imgsz), 6)
    rp = RandomPerspective(perspective=1.0)
    img = np.zeros((*m.hw, 1), np.uint8)
    rp.size = p.out_size(m.hw)
    with tape("replay", stage_tape(p)):
        _, matrix, scale = rp.affine_transform(img, p.border)
    np.testing.assert_array_equal(matrix, p.matrix(m.hw))
    assert scale == p.scale


@pytest.mark.parametrize("variant", ["train", "mixup", "close_mosaic"])
def test_pipeline_replay_reproduces_capture(samples, hyp, imgsz, variant):
    vh = {
        "train": hyp,
        "mixup": _with(hyp, mixup=1.0),
        "close_mosaic": _with(hyp, mosaic=0.0, mixup=0.0),
    }[variant]
    for seed in range(3):
        params, out = ref.capture_pipeline(samples, seed % len(samples), vh, imgsz, 10 + seed)
        # decoded parameters re-encode to the same draw sequence
        again = PipelineParams.from_tape(params.to_tape(), params.main.base, vh, imgsz)
        assert again == params
        _same_formatted(out, ref.pipeline_ref(samples, params, vh, imgsz))
        if variant == "mixup":
            assert params.use_mixup
        if variant == "close_mosaic":
            assert not params.main.use_mosaic and not params.use_mixup


@pytest.mark.parametrize("variant", ["train", "close_mosaic"])
def test_param_sampler_matches_ultralytics(samples, hyp, imgsz, variant):
    """``draw_pipeline_params`` (no images) yields exactly the parameters the real pipeline draws, same seed."""
    # mixup raised to 0.5 so twelve samples surely take both MixUp branches
    vh = _with(hyp, mixup=0.5) if variant == "train" else _with(hyp, mosaic=0.0, mixup=0.0)
    bases = [i % len(samples) for i in range(12)]
    captured = ref.capture_pipeline_sequence(samples, bases, vh, imgsz, 7)
    drawn = ref.draw_pipeline_params(bases, len(samples), vh, imgsz, 7)
    assert drawn == captured
    if variant == "train":
        assert any(p.use_mixup for p in captured) and any(not p.use_mixup for p in captured)


def test_replay_rejects_wrong_tape(samples, hyp, imgsz):
    """A tape that does not fit the code fails loudly instead of silently drawing fresh randomness."""
    params, _ = ref.capture_hsv(samples[0], hyp, 0)
    with pytest.raises(TapeError):
        ref.flip_ref(samples[0], params)  # HSV draw fed to RandomFlip


def test_reference_does_not_mutate_inputs(samples, hyp):
    before = samples[0].img.copy()
    ref.capture_hsv(samples[0], hyp, 0)
    np.testing.assert_array_equal(before, samples[0].img)
