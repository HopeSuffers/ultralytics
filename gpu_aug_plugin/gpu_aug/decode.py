# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""JPEG decode for the GPU training augmentation, and the decoded-image ring buffer feeding Mosaic.

Two decode backends produce the same thing, an RGB ``uint8`` CHW image whose long side is ``imgsz`` (as
``BaseDataset.load_image`` returns it, but RGB and channels-first, the layout of ``contract.py``):

- ``nvjpeg`` (default): ``torchvision.io.decode_jpeg(list, device="cuda")``, one batched call per training batch. The
  caller's current CUDA stream is synchronized before **every** CUDA decode call. torchvision's CUDA decoder writes its
  output outside the caller's stream order, so without the sync it can overwrite memory that kernels still queued on
  that stream read or write (reproduced in training: a device-side assert in the backward within ~25 iterations).
  The sync is free in a producer thread that owns a side stream; it makes ``decode`` safe to call from any stream.
- ``cpu``: libjpeg-turbo on the CPU, bit-identical to ``ultralytics.utils.patches.imread`` (``decode_cpu``: torchvision's
  CPU decoder, cv2 for resizes), run in the DataLoader workers (``JpegBytesDataset(decode="cpu")``). ``decode`` then
  only uploads.

``decode`` dispatches per item: a 1-D ``uint8`` tensor is JPEG bytes, a 3-D ``uint8`` tensor is an already decoded
image. So the pipeline calls the same function for both loader modes.

``RingBuffer`` keeps the last decoded images per rank on the GPU with Ultralytics' mosaic buffer semantics
(``base.py:130-131,250-255``, ``augment.py:505-523``); see its docstring.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.utils import LOGGER

BACKENDS = ("nvjpeg", "cpu")

# Documented per-image tolerance of nvJPEG vs cv2 (libjpeg-turbo) for the training JPEGs (2048x2048 baseline 4:2:0).
# Measured on 3000 real-world training JPEGs (torch 2.10 / torchvision 0.25, RTX 4080): per-channel
# mean |diff| mean 0.30 / 0.53 / 0.68 (R / G / B), worst 1.06; mean signed diff always negative (nvJPEG rounds down
# where libjpeg-turbo rounds: ~50 % of G values are 1 lower), mean -0.26 / -0.50 / -0.59, worst -0.98; PSNR 46.6-53.9
# dB; max |diff| 8-66 at a few chroma edges; 40-77 % of values equal. This misses the harness's level-1 budget
# (|mean signed| <= 0.25, mean |diff| <= 1.0), which only the ``cpu`` backend meets (bit-exact). The bias is ~0.2 % of
# the range, far below RandomHSV's +-40 % value gain.
NVJPEG_TOLERANCE = {"channel_mean_abs": 1.25, "channel_mean": 1.25, "min_psnr": 45.0}


def resized_hw(h0: int, w0: int, imgsz: int) -> tuple[int, int]:
    """Return the (h, w) ``BaseDataset.load_image`` (rect_mode=True) resizes an (h0, w0) image to."""
    r = imgsz / max(h0, w0)
    if r == 1:
        return h0, w0
    return min(math.ceil(h0 * r), imgsz), min(math.ceil(w0 * r), imgsz)


def decode_cpu(data: bytes | np.ndarray | torch.Tensor, imgsz: int | None = None, fast: bool = True) -> torch.Tensor:
    """Decode JPEG bytes on the CPU exactly like the CPU training pipeline, returning an RGB CHW uint8 tensor.

    Reference steps (``BaseDataset.load_image``): ``cv2.imdecode(..., IMREAD_COLOR)`` (``utils/patches.imread``), then
    when ``imgsz`` is given and the long side differs, ``cv2.resize`` with ``INTER_LINEAR`` to ``resized_hw``.

    Fast path (``fast=True``, used when no resize is needed): torchvision's CPU ``decode_jpeg`` (libjpeg-turbo, RGB,
    channels-first, EXIF orientation applied like ``IMREAD_COLOR``). It returns the same values as ``cv2.imdecode``
    (0 mismatches on 3000 train + 1000 val JPEGs of this dataset, and checked against ``load_image`` in the tests) at
    ~2.4x less CPU (4.9 vs 11.8 ms per 2048x2048 JPEG), and needs no BGR-HWC to RGB-CHW copy: it returns a CHW view of
    HWC memory, made contiguous after the upload by ``decode_list`` (a cheap GPU permute). Anything it rejects, and
    every image that needs a resize, takes the cv2 path.

    Args:
        data (bytes | np.ndarray | torch.Tensor): Encoded image bytes (1-D uint8).
        imgsz (int, optional): Training image size; None keeps the decoded size.
        fast (bool): Allow the torchvision fast path.

    Returns:
        (torch.Tensor): uint8 (3, H, W) RGB on the CPU (a channels-last view on the fast path).
    """
    buf = data.numpy() if isinstance(data, torch.Tensor) else np.frombuffer(data, np.uint8)
    if fast:
        from torchvision.io import ImageReadMode, decode_jpeg

        try:
            img = decode_jpeg(torch.from_numpy(buf), mode=ImageReadMode.RGB, apply_exif_orientation=True)
        except RuntimeError:
            img = None
        if img is not None and (imgsz is None or max(img.shape[1:]) == imgsz):
            return img
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("cv2.imdecode could not decode the image bytes")
    if imgsz is not None:
        h0, w0 = im.shape[:2]
        h, w = resized_hw(h0, w0, imgsz)
        if (h, w) != (h0, w0):
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.stack(cv2.split(im)[::-1]))  # BGR HWC -> RGB CHW (planar copy, cheaper than a transpose)


def _resize_gpu(img: torch.Tensor, imgsz: int) -> torch.Tensor:
    """Resize a CHW uint8 image to ``resized_hw`` with bilinear interpolation (cv2 INTER_LINEAR within +-1)."""
    h0, w0 = img.shape[-2:]
    h, w = resized_hw(h0, w0, imgsz)
    if (h, w) == (h0, w0):
        return img
    with torch.autocast(img.device.type, enabled=False):
        out = F.interpolate(img[None].float(), size=(h, w), mode="bilinear", align_corners=False, antialias=False)
    return out[0].round_().clamp_(0, 255).to(torch.uint8)


def _nvjpeg(jpegs: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    """Batched CUDA decode with the mandatory stream synchronization before the call.

    Falls back per image (CUDA single decode, then ``cv2``) when the batched call rejects an input, for example an
    unsupported JPEG variant. Errors are raised synchronously by torchvision before any output is used.
    """
    from torchvision.io import ImageReadMode, decode_jpeg

    torch.cuda.current_stream(device).synchronize()  # never remove: see the module docstring
    try:
        return decode_jpeg(jpegs, mode=ImageReadMode.RGB, device=device)
    except RuntimeError as e:
        LOGGER.warning(f"GPU JPEG decode of a batch of {len(jpegs)} failed ({e}); decoding one by one")
    out = []
    for j in jpegs:
        torch.cuda.current_stream(device).synchronize()
        try:
            out.append(decode_jpeg(j, mode=ImageReadMode.RGB, device=device))
        except RuntimeError:
            out.append(decode_cpu(j).to(device).contiguous())
    return out


def decode_list(
    items: Sequence[torch.Tensor], device: str | torch.device, imgsz: int | None = None, backend: str = "nvjpeg"
) -> list[torch.Tensor]:
    """Decode (or upload) a batch of images to ``device`` without stacking them.

    Args:
        items (Sequence[torch.Tensor]): Per image either JPEG bytes (1-D uint8, CPU) or an already decoded RGB CHW uint8
            image (3-D, from ``JpegBytesDataset(decode="cpu")``). Pinned CPU memory makes the uploads asynchronous.
        device (str | torch.device): Target device.
        imgsz (int, optional): Training image size; images whose long side differs are resized like ``load_image``
            (exact on the CPU path, bilinear on the GPU path). None keeps the decoded size.
        backend (str): ``"nvjpeg"`` decodes bytes on the GPU (requires a CUDA ``device``); ``"cpu"`` decodes bytes with
            ``cv2`` in this process and uploads (slow; for tests and machines without nvJPEG).

    Returns:
        (list[torch.Tensor]): uint8 (3, H, W) RGB images on ``device``, in input order.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown decode backend {backend!r}, expected one of {BACKENDS}")
    device = torch.device(device)
    out: list[torch.Tensor | None] = [None] * len(items)
    enc = [i for i, t in enumerate(items) if t.ndim == 1]
    for i, t in enumerate(items):
        if t.ndim == 3:
            out[i] = t.to(device, non_blocking=True).contiguous()
        elif t.ndim != 1:
            raise ValueError(f"expected 1-D JPEG bytes or a 3-D decoded image, got shape {tuple(t.shape)}")
    if enc:
        if backend == "nvjpeg" and device.type == "cuda":
            with torch.cuda.device(device):
                dec = _nvjpeg([items[i].contiguous() for i in enc], device)
        else:
            dec = [decode_cpu(items[i], imgsz).to(device, non_blocking=True).contiguous() for i in enc]
        for i, d in zip(enc, dec):
            out[i] = d
    if imgsz is not None:
        out = [_resize_gpu(o, imgsz) if o.device.type != "cpu" else o for o in out]
    return out


def decode(
    items: Sequence[torch.Tensor], device: str | torch.device, imgsz: int | None = None, backend: str = "nvjpeg"
) -> torch.Tensor:
    """Decode a batch like ``decode_list`` and stack it into one (n, 3, H, W) uint8 RGB tensor (equal sizes only)."""
    imgs = decode_list(items, device, imgsz, backend)
    return torch.stack(imgs, 0) if imgs else torch.empty((0, 3, 0, 0), dtype=torch.uint8, device=device)


class RingBuffer:
    """Decoded images of one rank for Mosaic partners, with Ultralytics' mosaic buffer semantics.

    Ultralytics (``BaseDataset.load_image``) appends every freshly loaded image index to ``dataset.buffer`` and, when the
    buffer then holds ``max_buffer_length`` entries, drops the oldest (``if 1 < len(buffer) >= max_buffer_length``),
    so after a push at most ``max_buffer_length - 1`` images remain. ``Mosaic.get_indexes`` then draws partners
    uniformly with replacement from all of them (``random.choices(buffer, k=3)``), the just-loaded main included.

    Here ``capacity`` is ``max_buffer_length`` (64 for batch 8: ``min(ni, 8 * batch, 1000)``) and the ring has exactly
    ``capacity - 1`` physical slots, written round-robin. So the valid slots after any push are always
    ``0 .. filled() - 1``, and "uniform over the buffer" is ``randint(0, filled())`` (``sample_partners``).

    Differences from the CPU, all statistically neutral: one ring per rank instead of one buffer per
    DataLoader worker; a whole batch (mains, then MixUp partners) is pushed before any mosaic of that batch draws; an
    index that is already in the buffer is pushed again instead of being returned from the cache without re-append
    (Ultralytics only hits this when a MixUp partner happens to be one of the 63 buffered images, p ~ 7e-4).

    Images live on the GPU in one preallocated tensor; labels stay on the CPU (they are tiny and their counts are needed
    on the host to build per-box owner vectors without a device sync). Use the ring from one CUDA stream (the producer
    stream): a push overwrites slots that earlier mosaics may still read, which stream order makes safe.

    Attributes:
        capacity (int): Ultralytics ``max_buffer_length``.
        n_slots (int): Physical slots, ``capacity - 1``.
        images (torch.Tensor | None): uint8 (n_slots, 3, H, W) RGB, allocated on the first push. Images smaller than
            (H, W) sit in the top-left corner; ``hw`` gives their size.
        count (int): Images pushed since the last ``reset``.
    """

    def __init__(self, capacity: int = 64, device: str | torch.device = "cuda", imgsz: int | None = None):
        """Create an empty ring.

        Args:
            capacity (int): Ultralytics ``max_buffer_length`` (>= 2).
            device (str | torch.device): Device of the image storage.
            imgsz (int, optional): Allocate (imgsz, imgsz) slots up front; default: the size of the first pushed image.
        """
        if capacity < 2:
            raise ValueError(f"RingBuffer capacity must be >= 2 (Ultralytics max_buffer_length), got {capacity}")
        self.capacity = capacity
        self.n_slots = capacity - 1
        self.device = torch.device(device)
        self.images: torch.Tensor | None = None
        if imgsz is not None:
            self._allocate(imgsz, imgsz)
        self.hw: list[tuple[int, int] | None] = [None] * self.n_slots
        self.index: list[int] = [-1] * self.n_slots  # dataset index per slot (-1 = empty / unknown)
        self.bboxes: list[torch.Tensor] = [torch.zeros((0, 4), dtype=torch.float32)] * self.n_slots
        self.cls: list[torch.Tensor] = [torch.zeros(0, dtype=torch.float32)] * self.n_slots
        self.count = 0

    def _allocate(self, h: int, w: int) -> None:
        self.images = torch.empty((self.n_slots, 3, h, w), dtype=torch.uint8, device=self.device)

    def reset(self) -> None:
        """Forget all images (Ultralytics starts with an empty buffer at training start and after close_mosaic)."""
        self.count = 0
        self.hw = [None] * self.n_slots
        self.index = [-1] * self.n_slots

    def filled(self) -> int:
        """Number of valid slots; they are exactly ``0 .. filled() - 1``."""
        return min(self.count, self.n_slots)

    def push(
        self,
        images: torch.Tensor | Sequence[torch.Tensor],
        bboxes: Sequence[torch.Tensor],
        cls: Sequence[torch.Tensor],
        indices: Sequence[int] | None = None,
    ) -> list[int]:
        """Store freshly decoded images with their raw labels, oldest first; return the slot of each.

        Args:
            images (torch.Tensor | Sequence[torch.Tensor]): (n, 3, H, W) or n x (3, h, w) uint8 RGB on ``device``.
            bboxes (Sequence[torch.Tensor]): n CPU tensors (k_i, 4) float32, normalized xywh as in ``labels.cache``.
            cls (Sequence[torch.Tensor]): n CPU tensors (k_i,) or (k_i, 1) float32.
            indices (Sequence[int], optional): Dataset index of each image (kept for replay and debugging).

        Returns:
            (list[int]): Slot of each pushed image, in push order.
        """
        n = len(images)
        if not (len(bboxes) == len(cls) == n) or (indices is not None and len(indices) != n):
            raise ValueError("push: images, bboxes, cls and indices must have the same length")
        if n > self.n_slots:
            raise ValueError(f"push of {n} images would evict images of the same push (ring has {self.n_slots} slots)")
        slots = []
        for k in range(n):
            img = images[k]
            if img.ndim != 3 or img.dtype != torch.uint8:
                raise ValueError(f"push expects uint8 (3, h, w) images, got {img.dtype} {tuple(img.shape)}")
            b, c = bboxes[k], cls[k]
            if b.device.type != "cpu" or c.device.type != "cpu":
                raise ValueError("push expects CPU label tensors (moving device labels back would sync the host)")
            h, w = img.shape[-2:]
            if self.images is None:
                self._allocate(h, w)
            H, W = self.images.shape[-2:]
            if h > H or w > W:
                raise ValueError(f"image {h}x{w} does not fit the ring's {H}x{W} slots")
            slot = self.count % self.n_slots
            if (h, w) == (H, W):
                self.images[slot].copy_(img, non_blocking=True)
            else:
                self.images[slot, :, :h, :w].copy_(img, non_blocking=True)
            self.hw[slot] = (int(h), int(w))
            self.index[slot] = -1 if indices is None else int(indices[k])
            self.bboxes[slot] = b.reshape(-1, 4).to(torch.float32)
            self.cls[slot] = c.reshape(-1).to(torch.float32)
            self.count += 1
            slots.append(slot)
        return slots

    def push_batch(
        self,
        images: torch.Tensor | Sequence[torch.Tensor],
        cls: torch.Tensor,
        bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        indices: Sequence[int] | None = None,
    ) -> list[int]:
        """``push`` with collated labels (``raw_cls``/``raw_bboxes``/``raw_batch_idx`` of a ``JpegBytesDataset`` batch).

        Args:
            images (torch.Tensor | Sequence[torch.Tensor]): n images as in ``push``.
            cls (torch.Tensor): CPU (N, 1) float32.
            bboxes (torch.Tensor): CPU (N, 4) float32 normalized xywh.
            batch_idx (torch.Tensor): CPU (N,) int64 image of each label in ``[0, n)``, non-decreasing.
            indices (Sequence[int], optional): Dataset index of each image.

        Returns:
            (list[int]): Slot of each pushed image.
        """
        b, c = split_labels(cls, bboxes, batch_idx, len(images))
        return self.push(images, b, c, indices)

    @property
    def labels(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """``labels[slot] = (cls (k,), bboxes (k, 4) normalized xywh)`` on the CPU: the ring protocol of ``mosaic.py``."""
        return list(zip(self.cls, self.bboxes))

    def sample_partners(self, n: int, k: int = 3, gen: np.random.Generator | None = None) -> np.ndarray:
        """Draw Mosaic partners like ``random.choices(buffer, k)``: uniform with replacement over the valid slots.

        Args:
            n (int): Rows (virtual samples).
            k (int): Partners per row (3 for mosaic4).
            gen (np.random.Generator, optional): Host generator (per rank); default a fresh unseeded one.

        Returns:
            (np.ndarray): int64 (n, k) slots.
        """
        f = self.filled()
        if f == 0:
            raise RuntimeError("sample_partners on an empty ring: push the batch's images first")
        gen = gen if gen is not None else np.random.default_rng()
        return gen.integers(0, f, size=(n, k), dtype=np.int64)

    def gather_boxes(self, slots: np.ndarray | torch.Tensor | Sequence[Sequence[int]]) -> dict[str, torch.Tensor]:
        """Concatenate the raw labels of a (V, T) slot table, row-major (sample, then tile), on the CPU.

        Args:
            slots (np.ndarray | torch.Tensor | Sequence[Sequence[int]]): Host (V, T) slots, e.g. ``MosaicParams.slots``
                before it is moved to the device.

        Returns:
            (dict[str, torch.Tensor]): CPU tensors ``bboxes`` (N, 4) float32 normalized xywh of the slot's image,
                ``cls`` (N,) float32, ``owner`` (N,) int64 row, ``tile`` (N,) int64 column.
        """
        table = np.asarray(slots.cpu() if isinstance(slots, torch.Tensor) else slots, dtype=np.int64)
        if table.ndim != 2:
            raise ValueError(f"gather_boxes expects a (V, T) slot table, got shape {table.shape}")
        f = self.filled()
        if table.size and (table.min() < 0 or table.max() >= f):
            raise ValueError(f"slot out of the valid range [0, {f})")
        flat = table.reshape(-1).tolist()
        counts = torch.tensor([len(self.cls[s]) for s in flat], dtype=torch.int64)
        V, T = table.shape
        rows = torch.arange(V, dtype=torch.int64).repeat_interleave(T)
        cols = torch.arange(T, dtype=torch.int64).repeat(V)
        empty = (torch.zeros((0, 4), dtype=torch.float32), torch.zeros(0, dtype=torch.float32))
        return {
            "bboxes": torch.cat([self.bboxes[s] for s in flat]) if flat else empty[0],
            "cls": torch.cat([self.cls[s] for s in flat]) if flat else empty[1],
            "owner": rows.repeat_interleave(counts),
            "tile": cols.repeat_interleave(counts),
        }

    def window(self) -> list[int]:
        """Dataset indices of the valid slots, oldest first (the Ultralytics ``dataset.buffer`` list)."""
        f = self.filled()
        start = self.count - f
        return [self.index[(start + i) % self.n_slots] for i in range(f)]


def split_labels(
    cls: torch.Tensor, bboxes: torch.Tensor, batch_idx: torch.Tensor, n: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split collated CPU labels into per-image lists (``batch_idx`` non-decreasing, values in ``[0, n)``).

    Returns:
        (tuple[list[torch.Tensor], list[torch.Tensor]]): Per image boxes (k_i, 4) and classes (k_i, 1).
    """
    counts = torch.bincount(batch_idx.to(torch.int64), minlength=n).tolist() if len(batch_idx) else [0] * n
    if len(counts) != n:
        raise ValueError(f"batch_idx refers to {len(counts)} images, expected {n}")
    return list(torch.split(bboxes, counts)), list(torch.split(cls, counts))
