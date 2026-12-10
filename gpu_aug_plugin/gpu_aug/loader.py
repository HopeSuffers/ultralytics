# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""CPU side of the GPU training augmentation: a dataset that reads JPEG bytes instead of decoding.

The DataLoader workers only read files and labels; decoding and every augmentation run on the GPU. What stays in the
worker is the one decision that needs another file: whether the sample gets a MixUp partner and which one. It is drawn
with Ultralytics' semantics (``BaseMixTransform.__call__`` and ``get_indexes``, ``augment.py:341-378,400-411``) from the
worker's ``random`` module, which ``seed_worker`` seeds like the CPU pipeline: ``random.uniform(0, 1) > p`` skips,
otherwise the partner is ``random.randint(0, len(dataset) - 1)``, uniform over the whole dataset (a fresh image that
goes through its own mosaic and perspective on the GPU). ``close_mosaic`` sets ``p`` to 0.

Per sample (``__getitem__``)::

    {
        "jpeg": uint8 (nbytes,) file bytes        # or uint8 (3, H, W) RGB when decode="cpu" (cv2 in the worker)
        "raw_cls": float32 (n, 1), "raw_bboxes": float32 (n, 4) normalized xywh   # copies of labels.cache
        "index": int, "im_file": str, "ori_shape": (h0, w0), "resized_shape": (h, w),
        "mix": None | {"jpeg", "raw_cls", "raw_bboxes", "index", "im_file"},      # the MixUp partner
    }

Per batch (``collate_fn``)::

    {
        "jpeg": list[Tensor] (B), "raw_cls": (N, 1), "raw_bboxes": (N, 4), "raw_batch_idx": int64 (N,) in [0, B),
        "mix_jpeg": list[Tensor] (Mx), "mix_owner": int64 (Mx,) main row of each partner,
        "mix_cls": (Nm, 1), "mix_bboxes": (Nm, 4), "mix_batch_idx": int64 (Nm,) in [0, Mx),
        "index": int64 (B,), "mix_index": int64 (Mx,), "decoded": bool,
        "im_file": tuple[str], "ori_shape": tuple, "resized_shape": tuple,
    }

The ``raw_``/``mix_`` prefixes keep a half-processed batch from ever being mistaken for the trainer's final batch
(``img``/``cls``/``bboxes``/``batch_idx``). ``decode.decode_list(batch["jpeg"] + batch["mix_jpeg"], device)`` turns
both loader modes into images.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from ultralytics.data.augment import Compose
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER

from .decode import decode_cpu, resized_hw


class JpegBytesDataset(YOLODataset):
    """``YOLODataset`` whose items are JPEG bytes plus raw labels; decoding and augmentation happen on the GPU.

    Labels, image list, ``single_cls``/``classes`` filtering and the ``labels.cache`` handling are inherited unchanged,
    so ``self.labels[i]`` is exactly what ``YOLODataset`` trains on. Only detection boxes are supported.

    Attributes:
        mixup (float): Probability that a sample gets a MixUp partner (``hyp.mixup``; 0 without augmentation, with
            ``rect``, and after ``close_mosaic``).
        decode (str): ``"gpu"`` returns the bytes; ``"cpu"`` decodes with ``cv2`` in the worker (fallback).
    """

    def __init__(self, *args, decode: str = "gpu", **kwargs):
        """Initialize like ``YOLODataset``; ``decode`` selects where JPEGs are decoded (``"gpu"`` or ``"cpu"``)."""
        if decode not in {"gpu", "cpu"}:
            raise ValueError(f"decode must be 'gpu' or 'cpu', got {decode!r}")
        self.decode = decode
        self.mixup = 0.0
        cache = kwargs.pop("cache", False)
        if cache:
            LOGGER.warning(
                f"JpegBytesDataset ignores cache={cache!r}: it reads JPEG bytes, decoded images live on the GPU"
            )
        super().__init__(*args, cache=False, **kwargs)
        if self.use_segments or self.use_keypoints or self.use_obb:
            raise NotImplementedError("JpegBytesDataset supports detection boxes only")
        if self.channels != 3:
            raise NotImplementedError("JpegBytesDataset supports 3-channel images only")
        for lb in self.labels:
            if not lb.get("normalized", True) or lb.get("bbox_format", "xywh") != "xywh":
                raise ValueError(f"expected normalized xywh labels, got {lb.get('bbox_format')} in {lb['im_file']}")

    def build_transforms(self, hyp: dict | None = None) -> Compose:
        """Record the MixUp probability; the GPU pipeline applies every transform.

        Mirrors ``YOLODataset.build_transforms``: MixUp only when augmenting and not ``rect``. ``close_mosaic`` calls
        this again with ``hyp.mixup = 0``.
        """
        self.mixup = float(hyp.mixup) if (self.augment and not self.rect and hyp is not None) else 0.0
        if self.augment and hyp is not None and (getattr(hyp, "cutmix", 0) or getattr(hyp, "copy_paste", 0)):
            LOGGER.warning("JpegBytesDataset draws MixUp partners only; cutmix and copy_paste are not supported")
        return Compose([])

    def _read(self, index: int) -> dict[str, Any]:
        """Bytes (or the CPU-decoded image) and raw labels of one dataset index."""
        lb = self.labels[index]
        data = np.fromfile(lb["im_file"], np.uint8)  # same first step as utils/patches.imread
        img = decode_cpu(data, self.imgsz) if self.decode == "cpu" else torch.from_numpy(data)
        return {
            "jpeg": img,
            "raw_cls": torch.from_numpy(np.array(lb["cls"], dtype=np.float32).reshape(-1, 1)),
            "raw_bboxes": torch.from_numpy(np.array(lb["bboxes"], dtype=np.float32).reshape(-1, 4)),
            "index": index,
            "im_file": lb["im_file"],
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one training sample's bytes, raw labels and its MixUp partner (or None)."""
        item = self._read(index)
        h0, w0 = self.labels[index]["shape"]
        item["ori_shape"] = (h0, w0)
        item["resized_shape"] = resized_hw(h0, w0, self.imgsz)
        item["mix"] = None
        if random.uniform(0, 1) <= self.mixup:  # BaseMixTransform.__call__: `if random.uniform(0, 1) > self.p: skip`
            item["mix"] = self._read(random.randint(0, len(self) - 1))  # BaseMixTransform.get_indexes
        return item

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Collate samples into the ``JpegBatch`` dict documented in the module docstring."""
        mixes = [(i, b["mix"]) for i, b in enumerate(batch) if b["mix"] is not None]

        def idx(items):
            return torch.cat([torch.full((len(it["raw_cls"]),), k, dtype=torch.int64) for k, it in enumerate(items)])

        def cat(items, key, cols):
            return torch.cat([it[key] for it in items]) if items else torch.zeros((0, cols), dtype=torch.float32)

        mix_items = [m for _, m in mixes]
        return {
            "jpeg": [b["jpeg"] for b in batch],
            "raw_cls": cat(batch, "raw_cls", 1),
            "raw_bboxes": cat(batch, "raw_bboxes", 4),
            "raw_batch_idx": idx(batch) if batch else torch.zeros(0, dtype=torch.int64),
            "mix_jpeg": [m["jpeg"] for m in mix_items],
            "mix_owner": torch.tensor([i for i, _ in mixes], dtype=torch.int64),
            "mix_cls": cat(mix_items, "raw_cls", 1),
            "mix_bboxes": cat(mix_items, "raw_bboxes", 4),
            "mix_batch_idx": idx(mix_items) if mix_items else torch.zeros(0, dtype=torch.int64),
            "index": torch.tensor([b["index"] for b in batch], dtype=torch.int64),
            "mix_index": torch.tensor([m["index"] for m in mix_items], dtype=torch.int64),
            "decoded": bool(batch) and batch[0]["jpeg"].ndim == 3,
            "im_file": tuple(b["im_file"] for b in batch),
            "ori_shape": tuple(b["ori_shape"] for b in batch),
            "resized_shape": tuple(b["resized_shape"] for b in batch),
        }
