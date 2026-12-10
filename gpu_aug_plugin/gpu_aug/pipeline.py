# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU training augmentation: orchestration of the stages and the producer thread that overlaps it with training.

``GPUAugment`` turns one raw ``JpegBatch`` from ``JpegBytesDataset`` (JPEG bytes + raw labels) into the standard
training batch (``img`` float32 ``/ 255`` NCHW, ``cls``, ``bboxes`` normalized xywh, ``batch_idx``) with the same
augmentation as Ultralytics' CPU ``v8_transforms``:

    mosaic phase:        upload -> ring push -> Mosaic4 + RandomPerspective (fused) -> MixUp -> RandomHSV -> RandomFlip
                         -> Format
    close_mosaic phase:  upload -> RandomPerspective (on the decoded image) -> RandomHSV -> RandomFlip -> Format

JPEGs are decoded in the DataLoader workers with the CPU pipeline's own decoder (bit-exact, no nvJPEG stream race);
``GPU_AUG_DECODE=gpu`` hands the bytes to the GPU instead (nvJPEG, ~0.5 grey levels darker than libjpeg-turbo).

``GPUAugLoader`` wraps the training ``InfiniteDataLoader``: a producer thread augments batch i+1 on a side CUDA stream
while the trainer runs batch i (queue depth 2, CUDA event handoff, ``record_stream``), which is what makes the GPU
pipeline cheaper than the CPU one. Off CUDA (tests, CPU smoke runs) every batch runs serially on the calling thread.
"""

from __future__ import annotations

import functools
import os
import queue
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import TORCH_2_0

from . import decode as decode_stage
from . import flip_format, hsv, mixup, mosaic, perspective
from .contract import Boxes, FlipParams, HSVParams, MixupParams, MosaicParams, PerspectiveParams

__all__ = ("BatchParams", "GPUAugLoader", "GPUAugment", "check_gpu_aug_args")


def check_gpu_aug_args(args: SimpleNamespace) -> None:
    """Raise if the training arguments ask for augmentation the GPU pipeline does not reproduce.

    The GPU pipeline implements exactly the detection ``v8_transforms`` path with full-size square images: Mosaic4
    (p 0 or 1), RandomPerspective, MixUp, RandomHSV, horizontal RandomFlip and Format. Anything else would silently
    train with different augmentation than the CPU path, so it is refused instead.

    Args:
        args (SimpleNamespace): Training arguments (``trainer.args``).
    """
    problems = []
    if getattr(args, "task", "detect") != "detect":
        problems.append(f"task={args.task} (only 'detect')")
    get = functools.partial(getattr, args)
    if get("mosaic", 1.0) not in {0.0, 1.0}:
        problems.append(f"mosaic={args.mosaic} (only 0.0 or 1.0)")
    for k in ("cutmix", "flipud", "bgr", "multi_scale"):
        if get(k, 0.0) > 0:
            problems.append(f"{k}={get(k)} (only 0.0)")
    if get("rect", False):
        problems.append("rect=True (train rect disables mosaic; not supported)")
    cache = get("cache", False)
    if cache is True or str(cache).lower() == "ram":  # the CPU Mosaic then draws partners from the whole dataset
        problems.append(f"cache={cache!r} (mosaic partners come from recently loaded images; use 'disk' or False)")
    if not TORCH_2_0:  # Triton ships with torch 2.0+, and the torch fallback uses APIs older torch lacks
        problems.append(f"torch=={torch.__version__} (2.0 or newer)")
    if getattr(args, "augmentations", None):
        problems.append("custom augmentations (Albumentations transforms) are not supported")
    if problems:
        raise ValueError(
            f"GPU augmentation does not support: {'; '.join(problems)}. "
            "Train these settings with the stock trainer (plain `yolo train`)."
        )
    try:  # the CPU pipeline adds Blur/MedianBlur/ToGray/CLAHE (p=0.01 each) when albumentations is installed
        import albumentations  # noqa: F401

        LOGGER.warning(
            "gpu_aug: albumentations is installed, so the CPU pipeline would apply its default transforms "
            "(Blur, MedianBlur, ToGray, CLAHE at p=0.01); the GPU pipeline does not."
        )
    except ImportError:
        pass


def _aug_mode(fn):
    """Run a pipeline entry point without autograd and with autocast off, whatever thread calls it: a caller inside
    the trainer's ``autocast(amp)`` would otherwise run box and grid math in fp16 and move boxes by pixels."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            return fn(self, *args, **kwargs)

    return wrapper


def _boxes_to(b: Boxes, device: torch.device) -> Boxes:
    """Move packed boxes to ``device`` (one small host-to-device copy per field, no sync)."""
    nb = device.type == "cuda"
    return Boxes(
        xyxy=b.xyxy.to(device, non_blocking=nb),
        cls=b.cls.to(device, non_blocking=nb),
        owner=b.owner.to(device, non_blocking=nb),
        valid=b.valid.to(device, non_blocking=nb),
    )


def _split_rows(b: Boxes, n: int) -> tuple[Boxes, Boxes]:
    """Split host-side boxes into rows ``< n`` and rows ``>= n`` (owners renumbered from 0); keeps the box order."""
    m = b.owner < n
    lo = Boxes(xyxy=b.xyxy[m], cls=b.cls[m], owner=b.owner[m], valid=b.valid[m])
    hi = Boxes(xyxy=b.xyxy[~m], cls=b.cls[~m], owner=b.owner[~m] - n, valid=b.valid[~m])
    return lo, hi


@dataclass
class BatchParams:
    """Every random parameter of one batch, drawn by ``GPUAugment.draw_*`` or injected by a replay test.

    Rows: ``perspective`` and ``mosaic`` cover the V = B + Mx virtual samples (mains first, then MixUp partners);
    ``hsv`` and ``flip`` the B mains; ``mixup`` the Mx partners. ``mosaic`` and ``mixup`` are None after close_mosaic.
    """

    perspective: PerspectiveParams
    hsv: HSVParams
    flip: FlipParams
    mosaic: MosaicParams | None = None
    mixup: MixupParams | None = None


class GPUAugment:
    """Detection training augmentation on the GPU, one instance per rank.

    Pixels run on the device in three fused kernels per batch: mosaic + warp of all virtual samples (it samples the
    virtual 4096² canvas straight from the ring, so no canvas is allocated), the MixUp blend, and HSV + flip + Format
    (uint8 in, float32 out). Box math runs once per batch on the host, where the raw labels already are, and the boxes
    move to the device in one copy before MixUp.

    Attributes:
        hyp (SimpleNamespace): Augmentation hyperparameters (training args).
        imgsz (int): Training image size; every decoded image must be ``imgsz x imgsz`` (no resize step).
        device (torch.device): The rank's CUDA device.
        gen (np.random.Generator): Per-rank host generator all stage parameters are drawn from.
        ring (RingBuffer): The last decoded images (mosaic partner window, Ultralytics ``dataset.buffer``).
        mosaic (bool): True in the mosaic phase, False after ``close_mosaic``.
        affine (bool): ``perspective == 0``: Ultralytics then warps with ``cv2.warpAffine``.
        channels_last (bool): Return ``img`` in channels_last memory format (the model is channels_last).

    Examples:
        >>> aug = GPUAugment(trainer.args, imgsz=2048, device=torch.device("cuda", 0), seed=0, rank=0)
        >>> batch = aug(jpeg_batch)  # standard batch: img, cls, bboxes, batch_idx, im_file, ...
    """

    def __init__(
        self,
        hyp: SimpleNamespace,
        imgsz: int,
        device: torch.device | str,
        seed: int = 0,
        rank: int = 0,
        ring_size: int = 64,
        channels_last: bool = True,
        decode_backend: str = "nvjpeg",
    ):
        """Initialize the pipeline for one rank.

        Args:
            hyp (SimpleNamespace): Augmentation hyperparameters (training args).
            imgsz (int): Training image size.
            device (torch.device | str): CUDA device of this rank.
            seed (int): Training seed; combined with ``rank`` for the host generator.
            rank (int): DDP rank (-1 or 0 for single-GPU training).
            ring_size (int): Ultralytics ``max_buffer_length`` = ``min(len(dataset), batch * 8, 1000)`` (64 for the
                per-rank batch 8); the ring keeps the last ``ring_size - 1`` decoded images like ``dataset.buffer``.
            channels_last (bool): Return the image batch in channels_last memory format.
            decode_backend (str): ``decode.decode`` backend for JPEG bytes, used only when the loader hands over bytes
                (``JpegBytesDataset(decode="gpu")``, opt-in); images the workers decoded (the default) are uploaded.
        """
        check_gpu_aug_args(hyp)
        self.hyp = hyp
        self.imgsz = int(imgsz)
        self.device = torch.device(device)
        self.gen = np.random.Generator(np.random.PCG64([int(seed), max(int(rank), 0), 0x9A11]))
        self.ring = decode_stage.RingBuffer(ring_size, device=self.device, imgsz=self.imgsz)
        self.mosaic = hyp.mosaic > 0
        self.affine = not hyp.perspective
        self.channels_last = channels_last
        self.decode_backend = decode_backend

    def close_mosaic(self, hyp: SimpleNamespace | None = None) -> None:
        """Switch to the close_mosaic phase: no Mosaic, no MixUp, RandomPerspective on the decoded image.

        The byte dataset's own ``close_mosaic`` sets the loader's MixUp probability to 0; MixUp partners that still
        arrive (none should after ``train_loader.reset()``) are ignored here.

        Args:
            hyp (SimpleNamespace, optional): Unused, accepted for symmetry with ``YOLODataset.close_mosaic``.
        """
        self.mosaic = False

    @_aug_mode
    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Augment one raw ``JpegBatch`` on the current CUDA stream; returns the standard training batch."""
        jpegs = list(batch["jpeg"])
        nb = len(jpegs)
        if self.mosaic:
            mix_jpegs = list(batch.get("mix_jpeg") or [])
            nm = len(mix_jpegs)
            imgs = self._decode(jpegs + mix_jpegs)
            # mains then partners enter the ring like the CPU buffer; labels stay on the host
            slots = self.ring.push_batch(
                imgs[:nb], batch["raw_cls"], batch["raw_bboxes"], batch["raw_batch_idx"], batch["index"].tolist()
            )
            if nm:
                slots += self.ring.push_batch(
                    imgs[nb:], batch["mix_cls"], batch["mix_bboxes"], batch["mix_batch_idx"], batch["mix_index"].tolist()
                )
            del imgs
            params = self.draw_mosaic(torch.tensor(slots, dtype=torch.int64), nb, batch["mix_owner"] if nm else None)
            img, boxes = self.apply_mosaic(nb, nm, params)
        else:
            imgs = self._decode(jpegs)
            bboxes, cls = decode_stage.split_labels(batch["raw_cls"], batch["raw_bboxes"], batch["raw_batch_idx"], nb)
            params = self.draw_plain(nb)
            img, boxes = self.apply_plain(imgs, list(zip(cls, bboxes)), params)
            del imgs
        out = self.finish(img, boxes, params)
        for k in ("im_file", "ori_shape", "resized_shape"):
            if k in batch:
                out[k] = batch[k]
        return out

    # Parameters --------------------------------------------------------------------------------------------------
    def draw_mosaic(
        self, slots: torch.Tensor, nb: int, mix_owner: torch.Tensor | None, ring_filled: int | None = None
    ) -> BatchParams:
        """Draw a mosaic-phase batch (order: mosaic, perspective, MixUp, HSV, flip).

        Args:
            slots (torch.Tensor): Ring slots of the V = nb + Mx decoded images, mains first.
            nb (int): Main images.
            mix_owner (torch.Tensor | None): Main row of each MixUp partner (rows nb.. of ``slots``).
            ring_filled (int, optional): Filled ring slots to draw partners from (default: the ring's own count).
        """
        v = len(slots)
        two, s = 2 * self.imgsz, self.imgsz
        filled = self.ring.filled() if ring_filled is None else ring_filled
        mp = mosaic.sample_params(slots, filled, s, self.gen)
        pp = perspective.sample_params(v, (two, two), (s, s), self.hyp, self.gen)
        mxp = mixup.sample_params(mix_owner, self.gen) if v > nb else None
        return BatchParams(perspective=pp, hsv=self._draw_hsv(nb), flip=self._draw_flip(nb), mosaic=mp, mixup=mxp)

    def draw_plain(self, nb: int) -> BatchParams:
        """Draw a close_mosaic-phase batch of ``nb`` images (order: perspective, HSV, flip)."""
        hw = (self.imgsz, self.imgsz)
        pp = perspective.sample_params(nb, hw, hw, self.hyp, self.gen)
        return BatchParams(perspective=pp, hsv=self._draw_hsv(nb), flip=self._draw_flip(nb))

    def _draw_hsv(self, nb: int) -> HSVParams:
        return hsv.sample_params(nb, self.gen, self.hyp.hsv_h, self.hyp.hsv_s, self.hyp.hsv_v)

    def _draw_flip(self, nb: int) -> FlipParams:
        return flip_format.sample_params(nb, self.gen, self.hyp.fliplr)

    # Stages ------------------------------------------------------------------------------------------------------
    @_aug_mode
    def apply_mosaic(self, nb: int, nm: int, params: BatchParams) -> tuple[torch.Tensor, Boxes]:
        """Mosaic4 + RandomPerspective of the nb mains and nm MixUp partners from the ring, then MixUp.

        One fused mosaic+warp launch for all V rows; the box math once for all rows on the host.
        """
        s, hw = self.imgsz, (self.imgsz, self.imgsz)
        images = self.ring.images
        warped = perspective.warp_mosaic(images, params.mosaic, params.perspective, s, hw, self.affine)
        b = mosaic.boxes(self.ring.labels, params.mosaic, s, tuple(images.shape[-2:]))  # host labels per slot
        b = perspective.transform_boxes(b, params.perspective, hw, self.affine)
        b_main, b_mix = _split_rows(b, nb)
        img, boxes = warped[:nb], _boxes_to(b_main, self.device)
        if nm:  # blends into the warped rows in place (they are this batch's own buffer)
            img, boxes = mixup.apply(img, boxes, warped[nb:], _boxes_to(b_mix, self.device), params.mixup, inplace=True)
        return img, boxes

    @_aug_mode
    def apply_plain(self, imgs: torch.Tensor, labels: list, params: BatchParams) -> tuple[torch.Tensor, Boxes]:
        """RandomPerspective of decoded ``imgs`` (close_mosaic; LetterBox is a no-op for imgsz images).

        Args:
            imgs (torch.Tensor): uint8 (B, 3, imgsz, imgsz) RGB on the device.
            labels (list): Per image ``(cls, bboxes_xywhn)`` host tensors.
            params (BatchParams): From ``draw_plain``.
        """
        hw = (self.imgsz, self.imgsz)
        out = perspective.warp(imgs, params.perspective, hw, self.affine)
        b = perspective.transform_boxes(perspective.boxes_from_labels(labels, hw), params.perspective, hw, self.affine)
        return out, _boxes_to(b, self.device)

    @_aug_mode
    def finish(self, img: torch.Tensor, boxes: Boxes, params: BatchParams) -> dict[str, Any]:
        """RandomHSV + RandomFlip + Format of the nb main images in one fused pass (uint8 in, float32 ``/ 255`` out,
        channels_last when asked), then the single compaction of valid boxes (the pipeline's one host sync)."""
        return flip_format.apply(
            img, boxes, params.flip, self.imgsz, hsv=params.hsv, channels_last=self.channels_last
        )

    # Helpers -----------------------------------------------------------------------------------------------------
    def _decode(self, jpegs: list[torch.Tensor]) -> torch.Tensor:
        """Decode JPEG bytes to (n, 3, imgsz, imgsz) uint8 RGB on the device, checking the size contract."""
        imgs = decode_stage.decode(jpegs, self.device, backend=self.decode_backend)
        if imgs.shape[-2:] != (self.imgsz, self.imgsz):
            raise ValueError(
                f"gpu_aug needs every training image to be exactly imgsz x imgsz ({self.imgsz}), got "
                f"{tuple(imgs.shape[-2:])}; the GPU pipeline has no resize step. Train this dataset with the stock trainer."
            )
        return imgs


class _Failure:
    """Exception carried from the producer thread to the consumer."""

    def __init__(self, exc: BaseException):
        self.exc = exc


class _Producer:
    """Thread that augments ``n`` batches from ``it`` on ``side`` and queues ``(batch, event)`` pairs."""

    def __init__(self, it, n: int, produce, device: torch.device, depth: int, stats: dict):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.it, self.n, self.produce, self.device, self.stats = it, n, produce, device, stats
        self.thread = threading.Thread(target=self._run, name="gpu_aug_producer", daemon=True)
        self.thread.start()

    def _put(self, item) -> bool:
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _run(self) -> None:
        try:
            torch.cuda.set_device(self.device)
            st = self.stats
            for _ in range(self.n):
                if self.stop.is_set():
                    return
                t0 = time.perf_counter()
                raw = next(self.it)
                t1 = time.perf_counter()
                item = self.produce(raw)
                t2 = time.perf_counter()
                st["loader_wait_s"] += t1 - t0
                st["produce_s"] += t2 - t1
                if not self._put(item):
                    return
                st["queue_full_s"] += time.perf_counter() - t2
        except BaseException as e:  # surface every failure (incl. StopIteration) in the training thread
            self._put(_Failure(e))

    def get(self):
        """Next ``(batch, event)``; re-raises a producer exception in the caller."""
        while True:
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                if not self.thread.is_alive() and self.q.empty():
                    raise RuntimeError("gpu_aug producer thread stopped without producing the next batch")
                continue
            if isinstance(item, _Failure):
                raise item.exc
            return item

    def close(self) -> None:
        """Stop the thread and drop queued batches."""
        self.stop.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=60)


class GPUAugLoader:
    """Training loader that yields GPU-augmented batches, produced one step ahead on a side CUDA stream.

    Wraps the ``InfiniteDataLoader`` of raw ``JpegBatch`` and forwards every other attribute (``dataset``,
    ``sampler``, ``num_workers``, ...) to it, so the trainer treats it like the CPU loader. Each epoch's iteration
    augments its first batch on the calling thread (so stage compilation never runs concurrently with the model's
    first compile), then starts a producer thread for the remaining batches: batch i+1 is decoded and augmented on a
    side stream while the trainer runs batch i. Queue depth 2; the consumer's stream waits on a CUDA event recorded
    after each batch, and ``record_stream`` keeps the caching allocator from reusing handed-over memory early.

    Attributes:
        loader (InfiniteDataLoader): The raw byte loader.
        aug (GPUAugment): The rank's augmentation pipeline.
        depth (int): Producer queue depth.
        overlap (bool): False runs every batch serially on the calling thread (debugging, env ``GPU_AUG_OVERLAP=0``).
        stats (dict): Cumulative host seconds: ``loader_wait_s`` (producer waiting for the DataLoader), ``produce_s``
            (launching a batch's augmentation, incl. its one sync), ``queue_full_s`` (producer ahead, queue full),
            ``consumer_wait_s`` (trainer waiting for a batch), and ``batches``.
    """

    def __init__(self, loader, aug: GPUAugment, depth: int = 2, overlap: bool | None = None):
        """Wrap ``loader`` (raw JpegBatch) with ``aug``."""
        self.loader = loader
        self.aug = aug
        self.depth = depth
        self.overlap = bool(int(os.environ.get("GPU_AUG_OVERLAP", 1))) if overlap is None else overlap
        self.cuda = aug.device.type == "cuda"
        self.side = None
        if self.cuda:
            self.side = torch.cuda.Stream(aug.device)
            self.side.wait_stream(torch.cuda.current_stream(aug.device))  # the ring was allocated on the current stream
            if getattr(getattr(aug, "ring", None), "images", None) is not None:  # freeing it waits for side-stream work
                aug.ring.images.record_stream(self.side)
        else:  # CPU (tests, smoke runs): no streams, every batch on the calling thread
            self.overlap = False
        self._producer: _Producer | None = None
        self.stats = dict(loader_wait_s=0.0, produce_s=0.0, queue_full_s=0.0, consumer_wait_s=0.0, batches=0)

    def __len__(self) -> int:
        """Batches per epoch, as the wrapped loader."""
        return len(self.loader)

    def __getattr__(self, name: str):
        """Forward unknown attributes (dataset, sampler, num_workers, batch_size, ...) to the wrapped loader."""
        if name in {"loader", "aug", "_producer", "stats"}:
            raise AttributeError(name)
        return getattr(self.loader, name)

    def reset(self) -> None:
        """Stop any producer and reset the wrapped loader (new workers, e.g. after ``close_mosaic``)."""
        self._stop()
        self.loader.reset()

    def _stop(self) -> None:
        if self._producer is not None:
            self._producer.close()
            self._producer = None

    def _produce(self, raw: dict[str, Any]):
        """Augment ``raw`` on the side stream; returns the batch and the event that marks it ready (None off CUDA)."""
        if not self.cuda:
            return self.aug(raw), None
        consumer = torch.cuda.default_stream(self.aug.device)  # the trainer runs on the default stream
        with torch.cuda.stream(self.side):
            out = self.aug(raw)
            for v in out.values():
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    v.record_stream(consumer)
            ev = torch.cuda.Event()
            ev.record(self.side)
        return out, ev

    def __iter__(self):
        """Yield ``len(self)`` augmented batches; the consumer's current stream waits for each one."""
        self._stop()
        n = len(self.loader)
        it = iter(self.loader)
        if n == 0:
            return
        try:
            first = self._produce(next(it))
            if self.overlap and n > 1:
                self._producer = _Producer(it, n - 1, self._produce, self.aug.device, self.depth, self.stats)
            for i in range(n):
                t0 = time.perf_counter()
                if i == 0:
                    out, ev = first
                    first = None
                elif self._producer is not None:
                    out, ev = self._producer.get()
                else:
                    out, ev = self._produce(next(it))
                self.stats["consumer_wait_s"] += time.perf_counter() - t0
                self.stats["batches"] += 1
                if ev is not None:
                    torch.cuda.current_stream(self.aug.device).wait_event(ev)
                yield out
        finally:
            self._stop()
