# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Matched-parameter test cases per stage: inputs, parameters and the CPU reference output.

Parameters come from two sources: draws captured from Ultralytics with fixed seeds (what training really samples),
and hand-picked extremes of each hyperparameter range (where implementations usually break). Shared by the tests and
``render_grids.py``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import reference as ref
from .params import FlipParams, FormatParams, HSVParams, MixUpParams, Mosaic4Params, PerspectiveParams
from .registry import implements
from .samples import Sample, crop_sample


@dataclass
class Case:
    """One matched comparison: ``inputs`` and ``params`` go to the implementation, ``ref`` is the expected output."""

    stage: str
    id: str
    inputs: Any
    params: Any
    ref: Any
    borderline: int = 0
    extra: dict = field(default_factory=dict)


def need(impl, method: str) -> None:
    """Skip the calling test when ``impl`` does not provide ``method``."""
    import pytest  # only needed under pytest; render_grids imports this module without it

    if not implements(impl, method):
        pytest.skip(f"{impl.name} does not implement {method}")


@contextlib.contextmanager
def trainer_autocast(device: str):
    """Run like ``preprocess_batch``: inside the trainer's enabled CUDA autocast.

    An implementation must switch autocast off itself; box or sampling-grid math that silently runs in fp16 here
    shows up as box or pixel errors in the parity tests.
    """
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        with torch.autocast("cuda", enabled=True):
            yield
    else:
        yield


def run(impl, method: str, *args):
    """Call ``impl.<method>(*args)`` the way the trainer would (inside ``trainer_autocast``)."""
    with trainer_autocast(impl.device):
        return getattr(impl, method)(*args)


def mosaic_border(imgsz: int) -> tuple[int, int]:
    return (-imgsz // 2, -imgsz // 2)


def decode_cases(items) -> list[Case]:
    return [
        Case(
            "decode", f"decode{i}", it.data, None, Sample(img=ref.decode_ref(it.data), bboxes=np.zeros((0, 4)), cls=[])
        )
        for i, it in enumerate(items)
    ]


def letterbox_cases(samples: list[Sample], imgsz: int) -> list[Case]:
    cases = []
    for i, s in enumerate(samples[:3]):
        cases.append(Case("letterbox", f"identity{i}", s, ((imgsz, imgsz), True), None))
        h, w = s.hw
        cropped = crop_sample(s, h, w * 3 // 4)  # non-square input: resize + vertical bars of padding
        cases.append(Case("letterbox", f"crop_down{i}", cropped, ((imgsz // 2, imgsz // 2), True), None))
        cases.append(Case("letterbox", f"crop_up{i}", crop_sample(s, h // 2, w // 3), ((imgsz, imgsz), True), None))
    for c in cases:
        c.ref = ref.letterbox_ref(c.inputs, *c.params)
    return cases


def mosaic_groups(samples: list[Sample]) -> list[list[Sample]]:
    """Rotate the sample list into groups of four (base first)."""
    n = len(samples)
    return [[samples[(i + k) % n] for k in range(4)] for i in range(n)]


def mosaic4_cases(samples: list[Sample], imgsz: int, seed: int) -> list[Case]:
    cases = []
    groups = mosaic_groups(samples)
    for i, g in enumerate(groups):
        params, out = ref.capture_mosaic4(g, imgsz, seed + 100 + i)
        cases.append(Case("mosaic4", f"seed{seed + 100 + i}", g, params, out))
    lo, hi = imgsz // 2, imgsz * 3 // 2
    for name, (xc, yc) in {"min": (lo, lo), "max": (hi, hi), "lo_hi": (lo, hi), "centre": (imgsz, imgsz)}.items():
        p = Mosaic4Params(xc=xc, yc=yc)
        cases.append(Case("mosaic4", f"extreme_{name}", groups[0], p, ref.mosaic4_ref(groups[0], p, imgsz)))
    return cases


def extreme_perspective(hyp, border: tuple[int, int]) -> dict[str, PerspectiveParams]:
    """Corners of the hyperparameter box: strongest rotation, scale, shear, translation and perspective."""
    d, s, sh, t, p = hyp.degrees, hyp.scale, hyp.shear, hyp.translate, hyp.perspective
    mode = bool(p)
    mk = lambda *v: PerspectiveParams(*v, border=border, perspective_mode=mode)  # noqa: E731
    return {
        "identity": mk(0, 0, 0, 1, 0, 0, 0.5, 0.5),
        "rot_max_scale_min": mk(0, 0, d, 1 - s, 0, 0, 0.5, 0.5),
        "rot_min_scale_max": mk(0, 0, -d, 1 + s, 0, 0, 0.5, 0.5),
        "shear_persp_max": mk(p, -p, 0, 1, sh, -sh, 0.5, 0.5),
        "translate_corner": mk(-p, p, d / 2, 1, -sh, sh, 0.5 - t, 0.5 + t),
        "all_max": mk(p, p, d, 1 + s, sh, sh, 0.5 + t, 0.5 + t),
        "all_min": mk(-p, -p, -d, 1 - s, -sh, -sh, 0.5 - t, 0.5 - t),
    }


def _borderline(sample: Sample, params: PerspectiveParams, rel: float = 1e-3) -> int:
    pre, post = ref.perspective_prefilter(sample, params)
    return int((ref.box_candidate_margins(pre, post) < rel).sum())


def perspective_cases(samples: list[Sample], hyp, imgsz: int, seed: int) -> list[Case]:
    cases = []
    border = mosaic_border(imgsz)
    mosaics = [ref.capture_mosaic4(g, imgsz, seed + 100 + i)[1] for i, g in enumerate(mosaic_groups(samples))]
    for i, m in enumerate(mosaics):
        params, out = ref.capture_perspective(m, hyp, border, seed + 200 + i)
        cases.append(Case("perspective", f"mosaic_seed{seed + 200 + i}", m, params, out, _borderline(m, params)))
    lb = [ref.letterbox_ref(s, (imgsz, imgsz)) for s in samples[:2]]
    for i, s in enumerate(lb):
        params, out = ref.capture_perspective(s, hyp, (0, 0), seed + 300 + i)
        cases.append(Case("perspective", f"letterbox_seed{seed + 300 + i}", s, params, out, _borderline(s, params)))
    for name, p in extreme_perspective(hyp, border).items():
        m = mosaics[0]
        cases.append(Case("perspective", f"extreme_{name}", m, p, ref.perspective_ref(m, p), _borderline(m, p)))
    if hyp.perspective:  # the affine branch (perspective=0) as well
        p = replace(extreme_perspective(hyp, border)["rot_max_scale_min"], perspective_mode=False)
        cases.append(Case("perspective", "affine_mode", mosaics[0], p, ref.perspective_ref(mosaics[0], p)))
    return cases


def mixup_cases(samples: list[Sample], hyp, imgsz: int, seed: int) -> list[Case]:
    border = mosaic_border(imgsz)
    warped = []
    for i, g in enumerate(mosaic_groups(samples)[:4]):
        _, m = ref.capture_mosaic4(g, imgsz, seed + 400 + i)
        warped.append(ref.capture_perspective(m, hyp, border, seed + 500 + i)[1].canonical())
    cases = []
    for i in range(len(warped)):
        pair = (warped[i], warped[(i + 1) % len(warped)])
        params, out = ref.capture_mixup(pair, seed + 600 + i)
        cases.append(Case("mixup", f"seed{seed + 600 + i}", pair, params, out))
    for r in (0.25, 0.5, 0.75):
        p = MixUpParams(r=r)
        cases.append(Case("mixup", f"r{r}", (warped[0], warped[1]), p, ref.mixup_ref((warped[0], warped[1]), p)))
    return cases


def hsv_cases(samples: list[Sample], hyp, seed: int) -> list[Case]:
    cases = []
    gains = (hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)
    for i, s in enumerate(samples):
        params, out = ref.capture_hsv(s, hyp, seed + 700 + i)
        cases.append(Case("hsv", f"seed{seed + 700 + i}", s, params, out))
    for name, u in {"max": (1, 1, 1), "min": (-1, -1, -1), "mixed": (1, -1, 1), "hue_wrap": (-1, 0.3, -0.2)}.items():
        p = HSVParams(u=tuple(float(x) for x in u), gains_hyp=gains)
        cases.append(Case("hsv", f"extreme_{name}", samples[0], p, ref.hsv_ref(samples[0], p)))
    return cases


def flip_cases(samples: list[Sample]) -> list[Case]:
    cases = []
    for i, s in enumerate(samples[:2]):
        for ud in (False, True):
            for lr in (False, True):
                p = FlipParams(ud=ud, lr=lr)
                cases.append(Case("flip", f"s{i}_ud{int(ud)}_lr{int(lr)}", s, p, ref.flip_ref(s, p)))
    return cases


def format_cases(samples: list[Sample], hyp, imgsz: int, seed: int) -> list[Case]:
    warped = [
        ref.capture_perspective(ref.letterbox_ref(s, (imgsz, imgsz)), hyp, (0, 0), seed + 800 + i)[1]
        for i, s in enumerate(samples[:2])
    ]
    cases = []
    for i, s in enumerate(warped + samples[:1]):
        for swap in (True, False):
            p = FormatParams(swap=swap)
            cases.append(Case("format", f"s{i}_swap{int(swap)}", s, p, ref.format_ref(s, p)))
    return cases


def pipeline_cases(samples: list[Sample], hyp, imgsz: int, seed: int, n: int) -> list[Case]:
    """Captured end-to-end draws: plain training draws, forced MixUp, and the close_mosaic phase."""
    variants = {
        "train": hyp,
        "mixup": _with(hyp, mixup=1.0),
        "close_mosaic": _with(hyp, mosaic=0.0, mixup=0.0, copy_paste=0.0, cutmix=0.0),
    }
    cases = []
    for vname, vh in variants.items():
        count = n if vname == "train" else max(2, n // 3)
        for k in range(count):
            s = seed + 900 + 37 * k + 1000 * list(variants).index(vname)
            base = k % len(samples)
            params, out = ref.capture_pipeline(samples, base, vh, imgsz, s)
            cases.append(Case("pipeline", f"{vname}_seed{s}", samples, params, out, extra={"hyp": vh}))
    return cases


def _with(hyp, **kw):
    from types import SimpleNamespace

    return SimpleNamespace(**{**vars(hyp), **kw})
