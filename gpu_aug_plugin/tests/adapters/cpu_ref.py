# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""``cpu_ref``: Ultralytics' CPU transforms plugged in as the implementation under test (self-consistency).

``cpu_ref_tensor`` returns the same results as torch tensors on the harness device, CHW and RGB with ``xywh``
normalized boxes, to exercise the output conversions a GPU adapter relies on.
"""

from __future__ import annotations

import numpy as np

from .. import reference as ref
from ..registry import StageImpl, register
from ..samples import Formatted, Sample


@register("cpu_ref")
class CpuReference(StageImpl):
    """Every stage delegates to ``tests.reference``."""

    def decode(self, data):
        return [Sample(img=ref.decode_ref(d), bboxes=np.zeros((0, 4), np.float32), cls=np.zeros((0, 1))) for d in data]

    def letterbox(self, samples, new_shape, scaleup=True):
        return [ref.letterbox_ref(s, new_shape, scaleup) for s in samples]

    def mosaic4(self, groups, params, imgsz):
        return [ref.mosaic4_ref(g, p, imgsz) for g, p in zip(groups, params)]

    def perspective(self, samples, params):
        return [ref.perspective_ref(s, p) for s, p in zip(samples, params)]

    def mixup(self, pairs, params):
        return [ref.mixup_ref(pair, p) for pair, p in zip(pairs, params)]

    def hsv(self, samples, params):
        return [ref.hsv_ref(s, p) for s, p in zip(samples, params)]

    def flip(self, samples, params):
        return [ref.flip_ref(s, p) for s, p in zip(samples, params)]

    def format(self, samples, params):
        return [ref.format_ref(s, p) for s, p in zip(samples, params)]

    def pipeline(self, pool, params, hyp, imgsz):
        return [ref.pipeline_ref(pool, p, hyp, imgsz) for p in params]

    def perspective_random(self, samples, hyp, border, seed):
        return [ref.capture_perspective(s, hyp, border, seed + i)[1] for i, s in enumerate(samples)]

    def mosaic4_random(self, groups, imgsz, seed):
        return [ref.capture_mosaic4(g, imgsz, seed + i)[1] for i, g in enumerate(groups)]

    def mixup_random(self, pairs, seed):
        return [ref.capture_mixup(pair, seed + i)[1] for i, pair in enumerate(pairs)]

    def hsv_random(self, samples, hyp, seed):
        return [ref.capture_hsv(s, hyp, seed + i)[1] for i, s in enumerate(samples)]

    def flip_random(self, samples, hyp, seed):
        return [ref.capture_flip(s, hyp, seed + i)[1] for i, s in enumerate(samples)]

    def pipeline_random(self, pool, bases, hyp, imgsz, seed):
        return ref.pipeline_random_ref(pool, bases, hyp, imgsz, seed)

    def draw_params(self, bases, pool_size, hyp, imgsz, seed):
        return ref.draw_pipeline_params(bases, pool_size, hyp, imgsz, seed)


def _as_tensor_sample(s: Sample, device: str) -> Sample:
    """Re-express a sample the way a GPU stage typically holds it: CHW RGB tensor, normalized xywh boxes."""
    import torch

    c = s.canonical()
    h, w = c.hw
    img = torch.from_numpy(np.ascontiguousarray(c.img[..., ::-1].transpose(2, 0, 1))).to(device)
    b = c.bboxes
    xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
    xywhn = xywh / np.array([w, h, w, h], dtype=np.float32)
    return Sample(
        img=img,
        bboxes=torch.from_numpy(xywhn.astype(np.float32)).to(device),
        cls=torch.from_numpy(c.cls).to(device).view(-1),
        bbox_format="xywh",
        normalized=True,
        channels="rgb",
        layout="chw",
        im_file=s.im_file,
        ori_shape=s.ori_shape,
        meta=dict(s.meta),
    )


def _as_tensor_formatted(f: Formatted, device: str) -> Formatted:
    """Formatted output as float tensors in [0, 1] on ``device``, like the trainer's batch after ``/ 255``."""
    import torch

    img = torch.as_tensor(np.asarray(f.img)).to(device).float() / 255
    return Formatted(
        img=img,
        bboxes=torch.as_tensor(np.asarray(f.bboxes)).to(device),
        cls=torch.as_tensor(np.asarray(f.cls)).to(device),
        im_file=f.im_file,
    )


@register("cpu_ref_tensor")
class CpuReferenceTensor(CpuReference):
    """``cpu_ref`` with outputs converted to device tensors (exercises ``Sample.canonical`` / ``Formatted``)."""

    def _wrap(self, out):
        if out and isinstance(out[0], Formatted):
            return [_as_tensor_formatted(f, self.device) for f in out]
        return [_as_tensor_sample(s, self.device) for s in out]

    def letterbox(self, samples, new_shape, scaleup=True):
        return self._wrap(super().letterbox(samples, new_shape, scaleup))

    def mosaic4(self, groups, params, imgsz):
        return self._wrap(super().mosaic4(groups, params, imgsz))

    def perspective(self, samples, params):
        return self._wrap(super().perspective(samples, params))

    def mixup(self, pairs, params):
        return self._wrap(super().mixup(pairs, params))

    def hsv(self, samples, params):
        return self._wrap(super().hsv(samples, params))

    def flip(self, samples, params):
        return self._wrap(super().flip(samples, params))

    def format(self, samples, params):
        return self._wrap(super().format(samples, params))

    def pipeline(self, pool, params, hyp, imgsz):
        return self._wrap(super().pipeline(pool, params, hyp, imgsz))
