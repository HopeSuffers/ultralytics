# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""``GPUAugTrainer``: Ultralytics' ``DetectionTrainer`` with the training augmentation on the GPU.

Use it with stock Ultralytics, without changing any Ultralytics file::

    from ultralytics import YOLO

    from gpu_aug import GPUAugTrainer

    YOLO("yolo11n.pt").train(trainer=GPUAugTrainer, data="data.yaml", imgsz=2048, device="0,1", val_loss=False)

The trainer overrides only ``DetectionTrainer`` hooks:

- ``build_dataset`` returns ``JpegBytesDataset`` for the training split (the workers read and decode images and
  labels, no augmentation); validation keeps the stock ``YOLODataset``.
- ``get_dataloader`` wraps the stock training loader in ``GPUAugLoader``, which runs ``GPUAugment`` (Mosaic4,
  RandomPerspective, MixUp, RandomHSV, RandomFlip, Format) on the rank's GPU one batch ahead of the trainer.
- ``preprocess_batch`` passes those batches through: they are already normalized, channels_last and on the device.
- ``set_model_attributes`` puts the model in channels_last (the layout of the batches) and ``save_model`` writes the
  checkpoint EMA in the default layout, so checkpoints stay ordinary Ultralytics checkpoints.
- ``_close_dataloader_mosaic`` also switches the GPU pipeline to its no-mosaic path.

Options of this package are passed like any training argument but are not Ultralytics arguments, so the trainer
removes them before Ultralytics checks its own (see ``OPTIONS``). Multi-GPU (DDP) training works as in stock
Ultralytics: it starts one worker process per GPU that imports ``gpu_aug.trainer.GPUAugTrainer``; the options reach
the workers through environment variables that ``train`` sets for the duration of the run.
"""

from __future__ import annotations

import contextlib
import os
from copy import copy
from typing import Any

import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .loader import JpegBytesDataset
from .pipeline import GPUAugLoader, GPUAugment, check_gpu_aug_args

__all__ = ("OPTIONS", "GPUAugTrainer", "pop_options")

# Options of this package: name -> (environment variable that carries it into DDP workers, default)
OPTIONS: dict[str, tuple[str, Any]] = {
    "gpu_aug": ("GPU_AUG", True),  # only True is accepted: cfgs written for the GPU fork carry `gpu_aug: True`
    "val_loss": ("GPU_AUG_VAL_LOSS", True),  # False skips val/*_loss during training (logged as 0, mAP unchanged)
    "gpu_aug_decode": ("GPU_AUG_DECODE", "cpu"),  # "cpu": decode in the workers (bit-exact); "gpu": nvJPEG
}


def _as_bool(key: str, v: Any) -> bool:
    """Return ``v`` as a bool, accepting the strings a cfg file or the command line produce."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in {"true", "false", "1", "0"}:
        return v.lower() in {"true", "1"}
    raise TypeError(f"'{key}={v!r}' is of invalid type {type(v).__name__}; '{key}' must be a bool (True or False)")


def pop_options(overrides: dict[str, Any], from_env: bool = False) -> dict[str, Any]:
    """Remove this package's options from ``overrides`` and return them validated, with defaults filled in.

    Args:
        overrides (dict): Training arguments; modified in place (the package's keys are removed).
        from_env (bool): Take options missing from ``overrides`` from their environment variables (DDP workers).

    Returns:
        (dict): ``{"gpu_aug": True, "val_loss": bool, "gpu_aug_decode": "cpu" | "gpu"}``.
    """
    opts = {}
    for key, (env, default) in OPTIONS.items():
        v = overrides.pop(key, None)
        if v is None and from_env:
            v = os.environ.get(env)
        opts[key] = default if v is None else v
    opts["gpu_aug"] = _as_bool("gpu_aug", opts["gpu_aug"])
    if not opts["gpu_aug"]:
        raise ValueError(
            "gpu_aug=False: GPUAugTrainer always augments on the GPU; train with the stock trainer instead"
        )
    opts["val_loss"] = _as_bool("val_loss", opts["val_loss"])
    opts["gpu_aug_decode"] = str(opts["gpu_aug_decode"]).lower()
    if opts["gpu_aug_decode"] not in {"cpu", "gpu"}:
        raise ValueError(f"gpu_aug_decode={opts['gpu_aug_decode']!r}; use 'cpu' (default, bit-exact) or 'gpu' (nvJPEG)")
    return opts


@contextlib.contextmanager
def _env(values: dict[str, str]):
    """Set environment variables for the duration of the block, then restore the previous values."""
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _no_loss(zeros: torch.Tensor):
    """A stand-in for ``model.loss`` during validation that returns zero loss items without running the loss."""

    def loss(*args, **kwargs):
        return zeros.clone(), zeros.clone()

    return loss


class GPUAugTrainer(DetectionTrainer):
    """Detection trainer whose training augmentation runs on the GPU, with the same result as the CPU pipeline.

    Attributes:
        gpu_aug_options (dict): This package's options (``OPTIONS``), resolved at construction.
        gpu_aug (GPUAugment | None): The rank's augmentation pipeline, created with the training loader.

    Examples:
        >>> from ultralytics import YOLO
        >>> from gpu_aug import GPUAugTrainer
        >>> YOLO("yolo11n.pt").train(trainer=GPUAugTrainer, data="coco8.yaml", epochs=1)  # doctest: +SKIP
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks=None):
        """Split this package's options off ``overrides``, then initialize the stock ``DetectionTrainer``.

        Args:
            cfg (dict, optional): Default configuration.
            overrides (dict, optional): Training arguments, plus this package's options (``OPTIONS``).
            _callbacks (list, optional): Callbacks.
        """
        overrides = dict(overrides or {})
        self.gpu_aug_options = pop_options(overrides, from_env=RANK != -1)  # DDP workers get them from `train`
        if not (os.getenv("PYTORCH_ALLOC_CONF") or os.getenv("PYTORCH_CUDA_ALLOC_CONF")):
            # GPU augmentation allocates on a side stream too: expandable segments keep the two block pools from
            # pinning ~16 GB reserved (inherited by the DDP workers, read at the first CUDA allocation)
            os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        super().__init__(cfg, overrides, _callbacks)
        check_gpu_aug_args(self.args)  # refuse unsupported settings before any model or dataset work
        self.gpu_aug: GPUAugment | None = None

    def train(self):
        """Train; the package's options are exported for the DDP worker processes while it runs."""
        env = {OPTIONS[k][0]: str(v) for k, v in self.gpu_aug_options.items()}
        with _env(env):
            return super().train()

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Return the byte dataset of the GPU pipeline for ``mode='train'`` and the stock dataset otherwise."""
        if mode != "train":
            return super().build_dataset(img_path, mode, batch)
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return JpegBytesDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=True,
            hyp=self.args,
            rect=False,
            cache=None,  # decoded images live in the GPU ring buffer (JpegBytesDataset ignores cache)
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.0,
            prefix=colorstr("train: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction,
            # JPEG decode in the workers, bit-exact with the CPU pipeline; gpu_aug_decode="gpu" opts into nvJPEG
            decode=self.gpu_aug_options["gpu_aug_decode"],
        )

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        """Return the stock loader, wrapped in ``GPUAugLoader`` for ``mode='train'``."""
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode != "train":
            return loader
        if self.device.type != "cuda":
            LOGGER.warning(f"GPUAugTrainer on device '{self.device}': the augmentation runs there serially (slow)")
        ring = min(len(loader.dataset), batch_size * 8, 1000)  # Ultralytics mosaic buffer (max_buffer_length)
        self.gpu_aug = GPUAugment(
            self.args, self.args.imgsz, self.device, seed=self.args.seed, rank=RANK, ring_size=ring
        )
        return GPUAugLoader(loader, self.gpu_aug)

    def preprocess_batch(self, batch: dict) -> dict:
        """Return ``batch`` unchanged: ``GPUAugLoader`` batches are augmented, normalized and on the device."""
        return batch

    def set_model_attributes(self):
        """Set the stock model attributes and put the model in channels_last, the memory format of the batches."""
        super().set_model_attributes()
        self.model = self.model.to(memory_format=torch.channels_last)  # same math, faster convolutions

    def save_model(self):
        """Save the checkpoint with the EMA in the default memory format (``fuse_conv_and_bn`` views the weights)."""
        ema = self.ema.ema if self.ema else None
        if ema is None:
            return super().save_model()
        ema.to(memory_format=torch.contiguous_format)
        try:
            return super().save_model()
        finally:
            ema.to(memory_format=torch.channels_last)

    def validate(self):
        """Validate; with ``val_loss=False`` the validator skips the loss (val/*_loss are logged as 0)."""
        if self.gpu_aug_options["val_loss"] or getattr(self, "loss_items", None) is None:
            return super().validate()
        zeros = torch.zeros_like(self.loss_items, device=self.device)
        model = (self.ema.ema if self.ema else None) or self.model
        targets = [m for m in (model, getattr(model, "_orig_mod", None)) if m is not None]
        for m in targets:
            m.__dict__["loss"] = _no_loss(zeros)  # shadows the bound method for this validation only
        try:
            return super().validate()
        finally:
            for m in targets:
                m.__dict__.pop("loss", None)

    def _close_dataloader_mosaic(self):
        """Stop mosaic in the dataloader and switch the GPU pipeline to its no-mosaic path."""
        super()._close_dataloader_mosaic()
        if self.gpu_aug is not None:
            self.gpu_aug.close_mosaic(hyp=copy(self.args))
