# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Statistical parity: the implementation draws its own parameters; output distributions must match Ultralytics'.

Used where draws cannot be matched (for example a CUDA generator). Both sides process the same inputs; the reference
uses Ultralytics with one seed, the implementation another seed, and per-output features (box count, box size and
position, per-channel mean, std, padding fraction) are compared with two-sample KS tests at ``GPU_AUG_STAT_ALPHA``.
With ``cpu_ref`` this checks the statistics machinery against two independent runs of the same code.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from . import config
from . import reference as ref
from .cases import mosaic_border, mosaic_groups, need, run
from .compare import assert_ok, compare_distributions

REF_SEED, CAND_SEED = 1_000_000, 2_000_000


@pytest.fixture(scope="session")
def stat_inputs(samples, hyp, imgsz):
    """Inputs repeated to ``GPU_AUG_STAT_N`` entries, plus mosaics for the perspective and mixup statistics."""
    n = config.stat_n()
    groups = mosaic_groups(samples)
    mosaics = [ref.capture_mosaic4(groups[i % len(groups)], imgsz, 5000 + i)[1] for i in range(len(groups))]
    return {
        "n": n,
        "samples": [samples[i % len(samples)] for i in range(n)],
        "groups": [groups[i % len(groups)] for i in range(n)],
        "mosaics": [mosaics[i % len(mosaics)] for i in range(n)],
        # MixUp runs after the perspective warp, on imgsz-sized images
        "pairs": [(samples[i % len(samples)], samples[(i + 1) % len(samples)]) for i in range(n)],
        "bases": [i % len(samples) for i in range(n)],
    }


def test_perspective_distribution(impl, stat_inputs, hyp, imgsz):
    need(impl, "perspective_random")
    x, border = stat_inputs["mosaics"], mosaic_border(imgsz)
    r = [ref.capture_perspective(m, hyp, border, REF_SEED + i)[1] for i, m in enumerate(x)]
    c = run(impl, "perspective_random", x, hyp, border, CAND_SEED)
    assert_ok(compare_distributions(r, c, "perspective"))


def test_mosaic4_distribution(impl, stat_inputs, imgsz):
    need(impl, "mosaic4_random")
    g = stat_inputs["groups"]
    r = [ref.capture_mosaic4(gr, imgsz, REF_SEED + i)[1] for i, gr in enumerate(g)]
    c = run(impl, "mosaic4_random", g, imgsz, CAND_SEED)
    assert_ok(compare_distributions(r, c, "mosaic4"))


def test_mixup_distribution(impl, stat_inputs):
    need(impl, "mixup_random")
    pairs = stat_inputs["pairs"]
    r = [ref.capture_mixup(p, REF_SEED + i)[1] for i, p in enumerate(pairs)]
    c = run(impl, "mixup_random", pairs, CAND_SEED)
    assert_ok(compare_distributions(r, c, "mixup"))


def test_hsv_distribution(impl, stat_inputs, hyp):
    need(impl, "hsv_random")
    s = stat_inputs["samples"]
    r = [ref.capture_hsv(x, hyp, REF_SEED + i)[1] for i, x in enumerate(s)]
    c = run(impl, "hsv_random", s, hyp, CAND_SEED)
    assert_ok(compare_distributions(r, c, "hsv"))


def _binomial_ok(k: int, n: int, p: float, z: float = 3.3) -> bool:
    """``k`` successes in ``n`` trials lie within ``z`` standard deviations of ``n * p``."""
    return abs(k - n * p) <= z * math.sqrt(max(n * p * (1 - p), 1e-12)) + 1e-9


def test_flip_rate(impl, stat_inputs, hyp):
    """Horizontal / vertical flip rates match ``fliplr`` / ``flipud`` (detected by comparing to the input)."""
    need(impl, "flip_random")
    s = stat_inputs["samples"]
    outs = run(impl, "flip_random", s, hyp, CAND_SEED)
    n_lr = n_ud = 0
    for x, o in zip(s, outs):
        a, b = x.canonical().img, o.canonical().img
        n_lr += int(np.array_equal(b, a[:, ::-1]) or np.array_equal(b, a[::-1, ::-1]))
        n_ud += int(np.array_equal(b, a[::-1]) or np.array_equal(b, a[::-1, ::-1]))
    n = len(s)
    assert _binomial_ok(n_lr, n, hyp.fliplr), f"lr flips {n_lr}/{n}, expected rate {hyp.fliplr}"
    assert _binomial_ok(n_ud, n, hyp.flipud), f"ud flips {n_ud}/{n}, expected rate {hyp.flipud}"


def test_pipeline_distribution(impl, stat_inputs, samples, hyp, imgsz):
    """Whole training samples: the distribution the model actually sees."""
    need(impl, "pipeline_random")
    bases = stat_inputs["bases"]
    r = [f.as_pixel_sample() for f in ref.pipeline_random_ref(samples, bases, hyp, imgsz, REF_SEED)]
    c = [f.as_pixel_sample() for f in run(impl, "pipeline_random", samples, bases, hyp, imgsz, CAND_SEED)]
    assert len(c) == len(bases)
    assert_ok(compare_distributions(r, c, "pipeline"))


def _param_columns(params) -> dict[str, np.ndarray]:
    """Flatten ``PipelineParams`` into named scalar columns (main and MixUp-partner chains pooled)."""
    cols: dict[str, list] = {}

    def add(k, v):
        cols.setdefault(k, []).append(float(v))

    for p in params:
        for chain in [p.main] + ([p.mixup_chain] if p.mixup_chain is not None else []):
            add("mosaic_applied", chain.use_mosaic)
            if chain.mosaic is not None:
                add("mosaic_xc", chain.mosaic.xc)
                add("mosaic_yc", chain.mosaic.yc)
                for i in chain.mosaic_indexes:
                    add("mosaic_tile_index", i)
            pp = chain.perspective
            for name in ("perspective_x", "perspective_y", "angle", "scale", "shear_x", "shear_y"):
                add(name, getattr(pp, name))
            add("translate_x", pp.translate_x)
            add("translate_y", pp.translate_y)
        add("mixup_applied", p.use_mixup)
        if p.mixup is not None:
            add("mixup_r", p.mixup.r)
            add("mixup_partner", p.mixup_chain.base)
        if p.hsv is not None:
            for k, name in enumerate(("hsv_u_h", "hsv_u_s", "hsv_u_v")):
                add(name, p.hsv.u[k])
        add("flip_lr", p.flip.lr)
        add("flip_ud", p.flip.ud)
        add("format_swap", p.format.swap)
    return {k: np.asarray(v) for k, v in cols.items()}


def test_param_distributions(impl, hyp, imgsz):
    """Level 2: the implementation's own parameter sampler vs Ultralytics' draws, no images.

    Continuous parameters: two-sample KS against ``GPU_AUG_PARAM_N`` (default 10,000) reference draws plus exact range
    bounds; Bernoulli decisions (mosaic, MixUp, flips, channel swap): within 3.3 binomial standard errors of the
    hyperparameter; pool indexes (mosaic tiles, MixUp partner): uniform over the pool.
    """
    import os

    from .compare import ks_2samp

    need(impl, "draw_params")
    n = int(os.environ.get("GPU_AUG_PARAM_N", "") or 10_000)
    pool_size = 64  # the Ultralytics mosaic buffer length
    bases = [i % pool_size for i in range(n)]
    cand = _param_columns(run(impl, "draw_params", bases, pool_size, hyp, imgsz, CAND_SEED))
    refc = _param_columns(ref.draw_pipeline_params(bases, pool_size, hyp, imgsz, REF_SEED))
    b = -imgsz // 2
    p, d, sc, sh, t = hyp.perspective, hyp.degrees, hyp.scale, hyp.shear, hyp.translate
    bounds = {
        "mosaic_xc": (-b, 2 * imgsz + b - 1),
        "mosaic_yc": (-b, 2 * imgsz + b - 1),
        "mosaic_tile_index": (0, pool_size - 1),
        "mixup_partner": (0, pool_size - 1),
        "perspective_x": (-p, p),
        "perspective_y": (-p, p),
        "angle": (-d, d),
        "scale": (1 - sc, 1 + sc),
        "shear_x": (-sh, sh),
        "shear_y": (-sh, sh),
        "translate_x": (0.5 - t, 0.5 + t),
        "translate_y": (0.5 - t, 0.5 + t),
        "hsv_u_h": (-1, 1),
        "hsv_u_s": (-1, 1),
        "hsv_u_v": (-1, 1),
        "mixup_r": (0, 1),
    }
    rates = {
        "mosaic_applied": hyp.mosaic,
        "mixup_applied": hyp.mixup,
        "flip_lr": hyp.fliplr,
        "flip_ud": hyp.flipud,
        "format_swap": 1 - hyp.bgr,
    }
    failures = []
    for key, rate in rates.items():
        v = cand.get(key, np.zeros(0))
        if len(v) and not _binomial_ok(int(v.sum()), len(v), rate):
            failures.append(f"{key}: rate {v.mean():.4f} over {len(v)}, expected {rate}")
    for key, (lo, hi) in bounds.items():
        a, c = refc.get(key, np.zeros(0)), cand.get(key, np.zeros(0))
        if len(a) and not len(c):
            failures.append(f"{key}: never drawn by the implementation")
            continue
        if not len(c):
            continue
        if c.min() < lo - 1e-12 or c.max() > hi + 1e-12:
            failures.append(f"{key}: range [{c.min():.6g}, {c.max():.6g}] outside [{lo}, {hi}]")
        if len(a) >= 50 and len(c) >= 50 and np.ptp(a) > 0:
            dks, pks = ks_2samp(a, c)
            if pks < 1e-3:
                failures.append(
                    f"{key}: KS D={dks:.4f} p={pks:.2e} (ref mean {a.mean():.5g}, cand mean {c.mean():.5g})"
                )
    assert not failures, "\n".join(failures)
