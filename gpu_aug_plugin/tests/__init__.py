# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Parity test harness for GPU training augmentation.

The harness compares a candidate implementation of each training augmentation stage against Ultralytics' own CPU
transforms in ``ultralytics.data.augment``, driven with identical random draws. See ``README.md`` in this folder.
"""
