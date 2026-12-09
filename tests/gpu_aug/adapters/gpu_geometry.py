# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""``gpu_geometry``: the GPU geometry stages (``ultralytics.data.gpu_augment.mosaic`` / ``perspective``).

Bridges the harness ``Sample`` / ``Params`` objects to the GPU contract: images become uint8 NCHW RGB tensors on the
harness device, labels become ``Boxes``, every call of a stage is one batched call, and the ``valid`` mask is compacted
here (in training that happens once at the end of the pipeline). Stages it does not cover (decode, mixup, HSV, flip,
format, pipeline) are covered by other adapters and are skipped for it.

``mosaic4`` runs the explicit canvas (``mosaic.apply``); ``mosaic4_fused`` is not a harness stage, the fused
mosaic + warp path is checked against the canvas path in ``test_gpu_geometry.py``.
"""

from __future__ import annotations

import numpy as np
import torch
from ultralytics.data.gpu_augment import mosaic as gmosaic
from ultralytics.data.gpu_augment import perspective as gpersp
from ultralytics.data.gpu_augment.contract import Boxes, MosaicParams

from .. import reference as ref
from ..params import Mosaic4Params, PerspectiveParams
from ..registry import StageImpl, register
from ..samples import Sample


def chw_rgb(img: np.ndarray) -> torch.Tensor:
    """HWC BGR uint8 numpy -> CHW RGB uint8 tensor."""
    return torch.from_numpy(np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)))


def xywhn_labels(s: Sample) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cls (n,), bboxes (n, 4) normalized xywh)`` of a sample, as the loader's ``raw_cls`` / ``raw_bboxes``."""
    b = np.asarray(s.bboxes, np.float32).reshape(-1, 4)
    if not (s.bbox_format == "xywh" and s.normalized):  # only dataset samples are xywhn; convert anything else
        c = s.canonical()
        h, w = c.hw
        x = c.bboxes.astype(np.float64)
        b = np.stack(
            [
                (x[:, 0] + x[:, 2]) / 2 / w,
                (x[:, 1] + x[:, 3]) / 2 / h,
                (x[:, 2] - x[:, 0]) / w,
                (x[:, 3] - x[:, 1]) / h,
            ],
            1,
        ).astype(np.float32)
    return torch.from_numpy(np.asarray(s.cls, np.float32).reshape(-1)), torch.from_numpy(b)


def pixel_boxes(s: Sample, device) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cls (n,), xyxy (n, 4))`` absolute pixel boxes of a sample, on ``device``."""
    c = s.canonical()
    return torch.from_numpy(c.cls.reshape(-1)).to(device), torch.from_numpy(c.bboxes.reshape(-1, 4)).to(device)


def split_samples(imgs: torch.Tensor, boxes: Boxes) -> list[Sample]:
    """Compact ``boxes`` by ``valid`` and split per owner into CHW RGB samples with xyxy pixel boxes."""
    imgs_cpu = imgs.cpu()  # harness outputs live on the host; keeping device views would pin every canvas on the GPU
    keep = boxes.valid.cpu().numpy()
    owner = boxes.owner.cpu().numpy()[keep]
    xyxy = boxes.xyxy.cpu().numpy()[keep]
    cls = boxes.cls.cpu().numpy()[keep]
    out = []
    for i in range(imgs.shape[0]):
        m = owner == i
        out.append(Sample(img=imgs_cpu[i], bboxes=xyxy[m], cls=cls[m].reshape(-1, 1), channels="rgb", layout="chw"))
    return out


def contract_mosaic_params(params: list[Mosaic4Params]) -> MosaicParams:
    """Harness centres -> ``MosaicParams`` over a ring laid out as 4 consecutive slots per group."""
    v = len(params)
    slots = torch.arange(4 * v, dtype=torch.int64).view(v, 4)
    center = torch.tensor([[p.yc, p.xc] for p in params], dtype=torch.int64).view(v, 2)
    return MosaicParams(slots=slots, center=center)


def contract_perspective_params(p: PerspectiveParams, in_hw: tuple[int, int]):
    """Harness draws -> contract ``PerspectiveParams`` for a source of ``in_hw``; also returns (out_hw, affine)."""
    out_w, out_h = p.out_size(in_hw)
    draws = [p.perspective_x, p.perspective_y, p.angle, p.scale, p.shear_x, p.shear_y, p.translate_x, p.translate_y]
    return gpersp.params_from_draws([draws], in_hw, (out_h, out_w)), (out_h, out_w), not p.perspective_mode


CHUNK = 8  # mosaic groups per GPU call (the ring holds 4 * CHUNK images of the batch)


@register("gpu_geometry")
class GpuGeometry(StageImpl):
    """Mosaic and RandomPerspective on ``self.device`` (Triton kernel on CUDA, torch reference math elsewhere)."""

    def _ring(self, groups: list[list[Sample]]):
        imgs = torch.stack([chw_rgb(s.canonical().img) for g in groups for s in g]).to(self.device)
        return imgs, [xywhn_labels(s) for g in groups for s in g]

    def mosaic4(self, groups, params, imgsz):
        outs = []
        for i in range(0, len(groups), CHUNK):  # bounded ring: CHUNK groups of 4 tiles per call
            canvas, boxes = gmosaic.apply(
                self._ring(groups[i : i + CHUNK]), contract_mosaic_params(params[i : i + CHUNK]), imgsz
            )
            outs += split_samples(canvas, boxes)
        return outs

    def perspective(self, samples, params):
        outs = []
        for s, p in zip(samples, params):  # inputs may differ in size (mosaic canvas vs letterboxed image)
            c = s.canonical()
            gp, out_hw, affine = contract_perspective_params(p, c.hw)
            cls, xyxy = pixel_boxes(c, self.device)
            n = len(cls)
            boxes = Boxes(
                xyxy,
                cls,
                torch.zeros(n, dtype=torch.int64, device=self.device),
                torch.ones(n, dtype=torch.bool, device=self.device),
            )
            img, out_boxes = gpersp.apply(chw_rgb(c.img)[None].to(self.device), boxes, gp, out_hw, affine=affine)
            outs += split_samples(img, out_boxes)
        return outs

    # Own randomness (statistical mode) ------------------------------------------------------------------------------

    def perspective_random(self, samples, hyp, border, seed):
        gen = np.random.default_rng(seed)
        outs = []
        for s in samples:
            c = s.canonical()
            h, w = c.hw
            out_hw = (h + 2 * border[0], w + 2 * border[1])
            gp = gpersp.sample_params(1, (h, w), out_hw, hyp, gen)
            cls, xyxy = pixel_boxes(c, self.device)
            n = len(cls)
            boxes = Boxes(
                xyxy,
                cls,
                torch.zeros(n, dtype=torch.int64, device=self.device),
                torch.ones(n, dtype=torch.bool, device=self.device),
            )
            img, out_boxes = gpersp.apply(
                chw_rgb(c.img)[None].to(self.device), boxes, gp, out_hw, affine=not hyp.perspective
            )
            outs += split_samples(img, out_boxes)
        return outs

    def mosaic4_random(self, groups, imgsz, seed):
        # The group fixes the tiles, so only the centre is the implementation's own draw here; partner sampling is
        # covered by draw_params and test_gpu_geometry.py.
        gen = np.random.default_rng(seed)
        centers = gmosaic.sample_params(torch.zeros(len(groups), dtype=torch.int64), 1, imgsz, gen).center
        params = [Mosaic4Params(xc=int(c[1]), yc=int(c[0])) for c in centers.tolist()]
        return self.mosaic4(groups, params, imgsz)

    def draw_params(self, bases, pool_size, hyp, imgsz, seed):
        """Ultralytics' draws with every geometry draw (mosaic partners, centre, the 8 perspective draws) replaced
        by the geometry samplers; MixUp, HSV, flip and Format draws stay Ultralytics' (other adapters cover them).
        """
        out = ref.draw_pipeline_params(bases, pool_size, hyp, imgsz, seed + 1)
        chains = [c for p in out for c in ([p.main] + ([p.mixup_chain] if p.mixup_chain is not None else []))]
        gen = np.random.default_rng(seed)
        mosaic_chains = [c for c in chains if c.use_mosaic]
        mp = gmosaic.sample_params([c.base for c in mosaic_chains], pool_size, imgsz, gen)
        for c, slots, ctr in zip(mosaic_chains, mp.slots.tolist(), mp.center.tolist()):
            c.mosaic_indexes = slots[1:]
            c.mosaic = Mosaic4Params(xc=ctr[1], yc=ctr[0])
        draws = gpersp.sample_params(len(chains), (2 * imgsz, 2 * imgsz), (imgsz, imgsz), hyp, gen).draws.tolist()
        for c, d in zip(chains, draws):
            pp = c.perspective
            (
                pp.perspective_x,
                pp.perspective_y,
                pp.angle,
                pp.scale,
                pp.shear_x,
                pp.shear_y,
                pp.translate_x,
                pp.translate_y,
            ) = d
        return out
