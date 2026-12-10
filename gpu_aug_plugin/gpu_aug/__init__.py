# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""GPU training augmentation for Ultralytics YOLO detection, equivalent to the CPU ``v8_transforms`` path.

``YOLO(...).train(trainer=GPUAugTrainer, ...)`` trains with stock Ultralytics and runs Mosaic4, RandomPerspective,
MixUp, RandomHSV, RandomFlip and Format on the GPU. See ``README.md``.
"""

from .pipeline import GPUAugLoader, GPUAugment, check_gpu_aug_args
from .trainer import GPUAugTrainer

__version__ = "0.1.0"
ULTRALYTICS_VERSION = "8.4.9"  # the Ultralytics release whose CPU transforms the GPU pipeline reproduces

__all__ = ("ULTRALYTICS_VERSION", "GPUAugLoader", "GPUAugTrainer", "GPUAugment", "check_gpu_aug_args")
