# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""CPU reference: Ultralytics 8.4.9's own transforms, run with injected (replayed) or freshly drawn parameters.

Nothing here re-implements an augmentation. Each ``*_ref`` function builds the real transform object from
``ultralytics.data.augment`` and runs it under an RNG tape, so the output is what training produces for those draws.
``capture_*`` functions draw parameters the way training does (seeded) and return both the decoded parameters and the
output; replaying the decoded parameters must reproduce that output bit for bit (``test_reference.py``).
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import cv2
import numpy as np

from .params import (
    ChainParams,
    FlipParams,
    FormatParams,
    HSVParams,
    MixUpParams,
    Mosaic4Params,
    PerspectiveParams,
    PipelineParams,
    stage_tape,
)
from .rng_tape import TapeReader, seed_all, tape
from .samples import Formatted, Sample, from_formatted_labels, from_labels, to_labels


class PoolDataset:
    """Minimal stand-in for ``YOLODataset`` over an in-memory pool, enough for ``v8_transforms``.

    ``buffer`` holds every pool index, like a warm training buffer: ``Mosaic`` picks its three extra tiles from it.
    """

    def __init__(self, samples: list[Sample]):
        self.samples = samples
        self.cache = None
        self.buffer = list(range(len(samples)))
        self.data = {}
        self.use_keypoints = False
        self.use_segments = False
        self.use_obb = False

    def __len__(self) -> int:
        return len(self.samples)

    def get_image_and_label(self, index: int) -> dict:
        return to_labels(self.samples[index])


def _hyp_copy(hyp) -> SimpleNamespace:
    return SimpleNamespace(**copy.deepcopy(vars(hyp)))


# Per-stage reference with injected parameters --------------------------------------------------------------------


def decode_ref(data: bytes) -> np.ndarray:
    """Decode JPEG bytes like ``ultralytics.utils.patches.imread`` (BGR uint8 HWC)."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def letterbox_ref(sample: Sample, new_shape: tuple[int, int], scaleup: bool = True) -> Sample:
    """``LetterBox(new_shape)`` as used before ``RandomPerspective`` when mosaic is off (``scaleup=False`` in val)."""
    from ultralytics.data.augment import LetterBox

    labels = to_labels(sample)
    return from_labels(LetterBox(new_shape=tuple(new_shape), scaleup=scaleup)(labels))


def mosaic4_ref(group: list[Sample], params: Mosaic4Params, imgsz: int) -> Sample:
    """``Mosaic._mosaic4`` of four loaded samples (base first) at the given centre."""
    from ultralytics.data.augment import Mosaic

    assert len(group) == 4, "mosaic4 takes the base sample plus three tiles"
    mosaic = Mosaic(PoolDataset(group), imgsz=imgsz, p=1.0, n=4)
    labels = to_labels(group[0])
    labels["mix_labels"] = [to_labels(s) for s in group[1:]]
    with tape("replay", stage_tape(params)):
        out = mosaic._mix_transform(labels)
    sample = from_labels(out)
    sample.meta["mosaic_border"] = out["mosaic_border"]
    return sample


def perspective_ref(sample: Sample, params: PerspectiveParams) -> Sample:
    """``RandomPerspective`` warp, box transform, clip and ``box_candidates`` filter for the given draws."""
    from ultralytics.data.augment import RandomPerspective

    # Only the truthiness of `perspective` matters once draws are injected (warpPerspective vs warpAffine).
    rp = RandomPerspective(perspective=1.0 if params.perspective_mode else 0.0, pre_transform=None)
    labels = to_labels(sample)
    labels["mosaic_border"] = tuple(params.border)
    with tape("replay", stage_tape(params)):
        out = rp(labels)
    return from_labels(out)


def mixup_ref(pair: tuple[Sample, Sample], params: MixUpParams) -> Sample:
    """``MixUp._mix_transform`` of two same-size samples (boxes of the first, then the second)."""
    from ultralytics.data.augment import MixUp

    a, b = (s.canonical() for s in pair)  # Instances.concatenate needs one box format
    labels = to_labels(a)
    labels["mix_labels"] = [to_labels(b)]
    with tape("replay", stage_tape(params)):
        out = MixUp(dataset=None, p=1.0)._mix_transform(labels)
    return from_labels(out)


def hsv_ref(sample: Sample, params: HSVParams) -> Sample:
    """``RandomHSV`` with the given draw."""
    from ultralytics.data.augment import RandomHSV

    labels = to_labels(sample)
    with tape("replay", stage_tape(params)):
        out = RandomHSV(*params.gains_hyp)(labels)
    return from_labels(out)


def flip_ref(sample: Sample, params: FlipParams) -> Sample:
    """``RandomFlip`` vertical then horizontal, as composed in ``v8_transforms``."""
    from ultralytics.data.augment import RandomFlip

    labels = to_labels(sample)
    with tape("replay", stage_tape(params)):
        labels = RandomFlip(direction="vertical", p=0.5)(labels)
        labels = RandomFlip(direction="horizontal", p=0.5)(labels)
    return from_labels(labels)


def make_format(bgr: float):
    """``Format`` exactly as ``YOLODataset.build_transforms`` configures it for detection training."""
    from ultralytics.data.augment import Format

    return Format(
        bbox_format="xywh",
        normalize=True,
        return_mask=False,
        return_keypoint=False,
        return_obb=False,
        batch_idx=True,
        mask_ratio=4,
        mask_overlap=True,
        bgr=bgr,
    )


def format_ref(sample: Sample, params: FormatParams) -> Formatted:
    """``Format`` (CHW tensor, optional BGR->RGB reversal, ``xywh`` normalized boxes)."""
    labels = to_labels(sample)
    with tape("replay", stage_tape(params)):
        out = make_format(bgr=0.5)(labels)
    return from_formatted_labels(out)


# Full training pipeline ------------------------------------------------------------------------------------------


def build_train_transforms(pool: list[Sample], hyp, imgsz: int):
    """``v8_transforms`` + ``Format`` over a pool, i.e. ``YOLODataset.build_transforms`` for detection training."""
    from ultralytics.data.augment import Albumentations, v8_transforms

    dataset = PoolDataset(pool)
    transforms = v8_transforms(dataset, imgsz, _hyp_copy(hyp))
    for t in transforms.transforms:
        if isinstance(t, Albumentations) and t.transform is not None:
            raise RuntimeError(
                "albumentations is installed here; the reference training runs without it, "
                "and its draws are not taped. Run the harness where albumentations is absent."
            )
    transforms.append(make_format(bgr=hyp.bgr))
    return dataset, transforms


def pipeline_ref(pool: list[Sample], params: PipelineParams, hyp, imgsz: int) -> Formatted:
    """One training sample through the real ``v8_transforms`` + ``Format`` with injected draws."""
    dataset, transforms = build_train_transforms(pool, hyp, imgsz)
    with tape("replay", params.to_tape()):
        out = transforms(dataset.get_image_and_label(params.main.base))
    return from_formatted_labels(out)


def capture_pipeline(pool: list[Sample], base: int, hyp, imgsz: int, seed: int) -> tuple[PipelineParams, Formatted]:
    """Run one training sample with seeded draws; return the decoded parameters and the output."""
    dataset, transforms = build_train_transforms(pool, hyp, imgsz)
    seed_all(seed)
    with tape("record") as t:
        out = transforms(dataset.get_image_and_label(base))
    return PipelineParams.from_tape(t, base, hyp, imgsz), from_formatted_labels(out)


def pipeline_random_ref(pool: list[Sample], bases: list[int], hyp, imgsz: int, seed: int) -> list[Formatted]:
    """Training samples for ``bases`` with Ultralytics' own randomness from ``seed`` (statistical mode)."""
    dataset, transforms = build_train_transforms(pool, hyp, imgsz)
    seed_all(seed)
    return [from_formatted_labels(transforms(dataset.get_image_and_label(b))) for b in bases]


def capture_pipeline_sequence(pool: list[Sample], bases: list[int], hyp, imgsz: int, seed: int) -> list[PipelineParams]:
    """Parameters of consecutive training samples drawn from one seeded stream (as ``pipeline_random_ref``)."""
    dataset, transforms = build_train_transforms(pool, hyp, imgsz)
    seed_all(seed)
    with tape("record") as t:
        for b in bases:
            transforms(dataset.get_image_and_label(b))
    return PipelineParams.sequence_from_tape(t, bases, hyp, imgsz)


def draw_pipeline_params(bases: list[int], pool_size: int, hyp, imgsz: int, seed: int) -> list[PipelineParams]:
    """Draw training parameters without touching any image, in Ultralytics' exact draw order and generators.

    Seeded identically, this returns the same parameters as ``capture_pipeline_sequence`` (asserted in
    ``test_reference.py``), so it is a fast reference for the parameter-distribution tests. ``pool_size`` plays the
    role of the dataset length and of the mosaic buffer (every pool index is in the buffer).
    """
    import random

    seed_all(seed)
    s = imgsz
    b = -s // 2  # Mosaic.border entry; centre draws are uniform(-b, 2 * s + b)
    lo_c, hi_c = -b, 2 * s + b
    gains = (hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)
    buffer = list(range(pool_size))

    def chain(base: int) -> ChainParams:
        gate = random.uniform(0, 1)
        indexes = mosaic = None
        if not gate > hyp.mosaic:
            indexes = random.choices(buffer, k=3)
            yc = int(random.uniform(lo_c, hi_c))
            xc = int(random.uniform(lo_c, hi_c))
            mosaic = Mosaic4Params(xc=xc, yc=yc)
        p, d, sc, sh, t = hyp.perspective, hyp.degrees, hyp.scale, hyp.shear, hyp.translate
        draws = [
            random.uniform(-p, p),
            random.uniform(-p, p),
            random.uniform(-d, d),
            random.uniform(1 - sc, 1 + sc),
            random.uniform(-sh, sh),
            random.uniform(-sh, sh),
            random.uniform(0.5 - t, 0.5 + t),
            random.uniform(0.5 - t, 0.5 + t),
        ]
        border = (-s // 2, -s // 2) if mosaic is not None else (0, 0)
        persp = PerspectiveParams(*draws, border=border, perspective_mode=bool(p))
        return ChainParams(base=base, mosaic_gate=gate, mosaic_indexes=indexes, mosaic=mosaic, perspective=persp)

    out = []
    for base in bases:
        main = chain(base)
        mixup_gate = random.uniform(0, 1)
        mixup_chain = mixup = None
        if not mixup_gate > hyp.mixup:
            mixup_chain = chain(random.randint(0, pool_size - 1))
            mixup = MixUpParams(r=float(np.random.beta(32.0, 32.0)))
        cutmix_gate = random.uniform(0, 1)
        hsv = None
        if any(gains):
            hsv = HSVParams(u=tuple(float(x) for x in np.random.uniform(-1, 1, 3)), gains_hyp=tuple(gains))
        flip = FlipParams(ud=random.random() < hyp.flipud, lr=random.random() < hyp.fliplr)
        fmt = FormatParams(swap=random.uniform(0, 1) > hyp.bgr)
        out.append(PipelineParams(main, mixup_gate, mixup_chain, mixup, cutmix_gate, hsv, flip, fmt))
    return out


# Per-stage capture: draw like training, keep the parameters ---------------------------------------------------------


def capture_mosaic4(group: list[Sample], imgsz: int, seed: int) -> tuple[Mosaic4Params, Sample]:
    from ultralytics.data.augment import Mosaic

    mosaic = Mosaic(PoolDataset(group), imgsz=imgsz, p=1.0, n=4)
    labels = to_labels(group[0])
    labels["mix_labels"] = [to_labels(s) for s in group[1:]]
    seed_all(seed)
    with tape("record") as t:
        out = mosaic._mix_transform(labels)
    sample = from_labels(out)
    sample.meta["mosaic_border"] = out["mosaic_border"]
    return Mosaic4Params.from_reader(TapeReader(t)), sample


def capture_perspective(sample: Sample, hyp, border: tuple[int, int], seed: int) -> tuple[PerspectiveParams, Sample]:
    from ultralytics.data.augment import RandomPerspective

    rp = RandomPerspective(
        degrees=hyp.degrees, translate=hyp.translate, scale=hyp.scale, shear=hyp.shear, perspective=hyp.perspective
    )
    labels = to_labels(sample)
    labels["mosaic_border"] = tuple(border)
    seed_all(seed)
    with tape("record") as t:
        out = rp(labels)
    params = PerspectiveParams.from_reader(TapeReader(t), border=tuple(border), perspective_mode=bool(hyp.perspective))
    return params, from_labels(out)


def capture_mixup(pair: tuple[Sample, Sample], seed: int) -> tuple[MixUpParams, Sample]:
    from ultralytics.data.augment import MixUp

    a, b = (s.canonical() for s in pair)
    labels = to_labels(a)
    labels["mix_labels"] = [to_labels(b)]
    seed_all(seed)
    with tape("record") as t:
        out = MixUp(dataset=None, p=1.0)._mix_transform(labels)
    return MixUpParams.from_reader(TapeReader(t)), from_labels(out)


def capture_hsv(sample: Sample, hyp, seed: int) -> tuple[HSVParams, Sample]:
    from ultralytics.data.augment import RandomHSV

    labels = to_labels(sample)
    seed_all(seed)
    with tape("record") as t:
        out = RandomHSV(hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)(labels)
    return HSVParams.from_reader(TapeReader(t), (hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)), from_labels(out)


def capture_flip(sample: Sample, hyp, seed: int) -> tuple[FlipParams, Sample]:
    from ultralytics.data.augment import RandomFlip

    labels = to_labels(sample)
    seed_all(seed)
    with tape("record") as t:
        labels = RandomFlip(direction="vertical", p=hyp.flipud)(labels)
        labels = RandomFlip(direction="horizontal", p=hyp.fliplr)(labels)
    return FlipParams.from_reader(TapeReader(t), hyp.flipud, hyp.fliplr), from_labels(labels)


def perspective_prefilter(sample: Sample, params: PerspectiveParams) -> tuple[np.ndarray, np.ndarray]:
    """Boxes before the ``box_candidates`` filter: (scaled input boxes, transformed + clipped boxes), xyxy pixels.

    Used to tell which boxes sit within rounding distance of a filter threshold, where a float32 GPU warp may keep or
    drop a box differently from the float32 CPU path without either being wrong.
    """
    from ultralytics.data.augment import RandomPerspective

    c = sample.canonical()
    rp = RandomPerspective(perspective=1.0 if params.perspective_mode else 0.0)
    m = params.matrix(c.hw)
    w, h = params.out_size(c.hw)
    new = rp.apply_bboxes(c.bboxes.astype(np.float32), m)
    new[:, [0, 2]] = new[:, [0, 2]].clip(0, w)
    new[:, [1, 3]] = new[:, [1, 3]].clip(0, h)
    return c.bboxes * params.scale, new


def box_candidate_margins(box1: np.ndarray, box2: np.ndarray, area_thr: float = 0.10) -> np.ndarray:
    """Smallest relative distance of each box to a ``box_candidates`` threshold (wh 2 px, aspect 100, area ratio)."""
    eps = 1e-16
    w1, h1 = box1[:, 2] - box1[:, 0], box1[:, 3] - box1[:, 1]
    w2, h2 = box2[:, 2] - box2[:, 0], box2[:, 3] - box2[:, 1]
    ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    area = w2 * h2 / (w1 * h1 + eps)
    margins = np.stack(
        [np.abs(w2 - 2) / 2, np.abs(h2 - 2) / 2, np.abs(area - area_thr) / area_thr, np.abs(ar - 100) / 100], 1
    )
    return margins.min(1) if len(margins) else np.zeros(0)
