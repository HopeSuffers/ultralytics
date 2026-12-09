# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""``gpu_pipeline``: the whole GPU training augmentation (``GPUAugment``) end to end under the parity harness.

It runs the integration code the trainer runs (``GPUAugment.apply_mosaic`` / ``apply_plain`` / ``finish``, i.e. the
chunked Mosaic4 + RandomPerspective of mains and MixUp partners, the MixUp assembly, HSV, flip and the final
compaction) over whatever stage modules ``ultralytics/data/gpu_augment`` holds. Matched mode feeds it the CPU
reference's exact draws (``pipeline``); statistical mode lets it draw its own (``pipeline_random``, ``draw_params``).

Pool images go into the GPU ring buffer in pool order, so ring slot ``i`` is pool index ``i``.
"""

from __future__ import annotations

import numpy as np

from ..params import ChainParams, FlipParams, FormatParams, HSVParams, MixUpParams, Mosaic4Params, PipelineParams
from ..params import PerspectiveParams as HarnessPerspective
from ..registry import StageImpl, register
from ..samples import Formatted


def _draws(p: HarnessPerspective) -> list[float]:
    return [p.perspective_x, p.perspective_y, p.angle, p.scale, p.shear_x, p.shear_y, p.translate_x, p.translate_y]


@register("gpu_pipeline")
class GpuPipeline(StageImpl):
    """``GPUAugment`` (full pipeline) with the stage modules present in the work copy."""

    def _aug(self, hyp, imgsz: int, ring_size: int = 64):
        import torch

        from ultralytics.data.gpu_augment import GPUAugment

        if not str(self.device).startswith("cuda"):
            import pytest

            pytest.skip("gpu_pipeline needs a CUDA device")
        return GPUAugment(hyp, imgsz, torch.device(self.device), seed=0, rank=0, ring_size=ring_size,
                          channels_last=False)

    @staticmethod
    def _pool_tensors(pool, imgsz: int, device):
        """Pool samples -> (n, 3, imgsz, imgsz) uint8 RGB on ``device`` and per-image raw ``(cls, xywhn)`` labels."""
        import torch

        imgs, raw = [], []
        for s in pool:
            c = s.canonical()
            if c.hw != (imgsz, imgsz):
                import pytest

                pytest.skip(f"gpu_pipeline needs {imgsz}x{imgsz} pool images, got {c.hw}")
            imgs.append(torch.from_numpy(np.ascontiguousarray(c.img[..., ::-1].transpose(2, 0, 1))))
            b = c.bboxes.astype(np.float32)
            xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
            raw.append((torch.from_numpy(c.cls.reshape(-1, 1)), torch.from_numpy((xywh / imgsz).astype(np.float32))))
        return torch.stack(imgs).to(device), raw

    @staticmethod
    def _split(out: dict, n: int, files: list[str]) -> list[Formatted]:
        bi = out["batch_idx"].long()
        return [
            Formatted(img=out["img"][i], bboxes=out["bboxes"][bi == i], cls=out["cls"][bi == i], im_file=files[i])
            for i in range(n)
        ]

    def _contract_params(self, chains: list[ChainParams], params: list[PipelineParams], slots, src: int, imgsz: int):
        """Harness draws -> ``BatchParams`` of the contract (mains' chains first, then the MixUp partners')."""
        import torch

        from ultralytics.data.gpu_augment.contract import FlipParams as CFlip
        from ultralytics.data.gpu_augment.contract import HSVParams as CHSV
        from ultralytics.data.gpu_augment.contract import MixupParams, MosaicParams, PerspectiveParams
        from ultralytics.data.gpu_augment.pipeline import BatchParams

        mosaic = None
        if chains[0].use_mosaic:
            mosaic = MosaicParams(
                slots=torch.tensor([[slots[c.base], *(slots[i] for i in c.mosaic_indexes)] for c in chains]),
                center=torch.tensor([[c.mosaic.yc, c.mosaic.xc] for c in chains], dtype=torch.int64),
            )
        persp = PerspectiveParams(
            draws=torch.tensor([_draws(c.perspective) for c in chains], dtype=torch.float64),
            M=torch.from_numpy(np.stack([c.perspective.matrix((src, src)) for c in chains]).astype(np.float32)),
            sc=torch.tensor([c.perspective.scale for c in chains], dtype=torch.float32),
        )
        mix = [i for i, p in enumerate(params) if p.use_mixup]
        mixup = None
        if mix:
            mixup = MixupParams(
                owner=torch.tensor(mix, dtype=torch.int64),
                r=torch.tensor([params[i].mixup.r for i in mix], dtype=torch.float64),
            )
        gains = [p.hsv.gains if p.hsv is not None else np.zeros(3) for p in params]
        for p in params:
            assert not p.flip.ud and p.format.swap, "gpu_pipeline supports flipud=0 and bgr=0 only"
        return BatchParams(
            perspective=persp,
            hsv=CHSV(gains=torch.from_numpy(np.stack(gains).astype(np.float64))),
            flip=CFlip(lr=torch.tensor([p.flip.lr for p in params])),
            mosaic=mosaic,
            mixup=mixup,
        )

    def _run(self, aug, pool, params: list[PipelineParams], imgsz: int) -> list[Formatted]:
        imgs, raw = self._pool_tensors(pool, imgsz, aug.device)
        nb = len(params)
        files = [pool[p.main.base].im_file for p in params]
        if params[0].main.use_mosaic:
            slots = aug.ring.push(imgs, [b for _, b in raw], [c for c, _ in raw])
            partners = [p.mixup_chain for p in params if p.use_mixup]
            bp = self._contract_params([p.main for p in params] + partners, params, slots, 2 * imgsz, imgsz)
            img, boxes = aug.apply_mosaic(nb, len(partners), bp)
        else:
            assert not any(p.use_mixup for p in params), "MixUp in the close_mosaic phase"
            bases = [p.main.base for p in params]
            bp = self._contract_params([p.main for p in params], params, None, imgsz, imgsz)
            img, boxes = aug.apply_plain(imgs[bases], [raw[b] for b in bases], bp)
        return self._split(aug.finish(img, boxes, bp), nb, files)

    # Matched parameters ---------------------------------------------------------------------------------------------
    def pipeline(self, pool, params, hyp, imgsz):
        return self._run(self._aug(hyp, imgsz, ring_size=max(64, len(pool) + 1)), pool, params, imgsz)

    # Own randomness -------------------------------------------------------------------------------------------------
    def _own_params(self, aug, bases: list[int], pool_size: int, hyp, imgsz: int) -> list[PipelineParams]:
        """Draw like the trainer: MixUp coin and partner as the byte loader does, the rest via ``GPUAugment.draw_*``.

        The ring is treated as holding pool indexes ``0..pool_size-1`` in slots ``0..pool_size-1``.
        """
        import torch

        gen = aug.gen
        mix_partner = [int(gen.integers(pool_size)) if gen.random() < hyp.mixup else None for _ in bases]
        owner = [i for i, m in enumerate(mix_partner) if m is not None]
        nb = len(bases)
        if aug.mosaic:
            v_slots = torch.tensor(bases + [mix_partner[i] for i in owner], dtype=torch.int64)
            bp = aug.draw_mosaic(v_slots, nb, torch.tensor(owner, dtype=torch.int64) if owner else None, pool_size)
        else:
            owner, mix_partner = [], [None] * nb
            bp = aug.draw_plain(nb)
        border = (-imgsz // 2, -imgsz // 2) if aug.mosaic else (0, 0)

        def chain(row: int, base: int) -> ChainParams:
            d = bp.perspective.draws[row].tolist()
            persp = HarnessPerspective(*d, border=border, perspective_mode=bool(hyp.perspective))
            if bp.mosaic is None:
                return ChainParams(base=base, mosaic_gate=1.0, mosaic_indexes=None, mosaic=None, perspective=persp)
            sl = bp.mosaic.slots[row].tolist()
            yc, xc = bp.mosaic.center[row].tolist()
            return ChainParams(base=base, mosaic_gate=0.0, mosaic_indexes=sl[1:], mosaic=Mosaic4Params(xc=xc, yc=yc),
                               perspective=persp)

        out = []
        gains_hyp = (hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)
        for i, b in enumerate(bases):
            j = owner.index(i) if i in owner else None
            g = bp.hsv.gains[i].numpy()
            u = tuple(float(x) for x in np.where(np.asarray(gains_hyp) > 0, g / np.maximum(gains_hyp, 1e-300), 0))
            out.append(PipelineParams(
                main=chain(i, b),
                mixup_gate=0.0 if j is not None else 1.0,
                mixup_chain=chain(nb + j, mix_partner[i]) if j is not None else None,
                mixup=MixUpParams(r=float(bp.mixup.r[j])) if j is not None else None,
                cutmix_gate=1.0,
                hsv=HSVParams(u=u, gains_hyp=gains_hyp),
                flip=FlipParams(ud=False, lr=bool(bp.flip.lr[i])),
                format=FormatParams(swap=True),
            ))
        return out

    def draw_params(self, bases, pool_size, hyp, imgsz, seed):
        aug = self._aug(hyp, imgsz, ring_size=pool_size + 1)
        aug.gen = np.random.Generator(np.random.PCG64(seed))
        return self._own_params(aug, list(bases), pool_size, hyp, imgsz)

    def pipeline_random(self, pool, bases, hyp, imgsz, seed):
        aug = self._aug(hyp, imgsz, ring_size=max(64, len(pool) + 1))
        aug.gen = np.random.Generator(np.random.PCG64(seed))
        params = self._own_params(aug, list(bases), len(pool), hyp, imgsz)
        out = []
        for i in range(0, len(params), 8):  # trainer-sized batches
            out += self._run(self._aug(hyp, imgsz, ring_size=max(64, len(pool) + 1)), pool, params[i : i + 8], imgsz)
        return out
