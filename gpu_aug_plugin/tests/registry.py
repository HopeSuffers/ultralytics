# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Adapter registry: the stage interface the parity tests call, and how implementations plug into it.

An implementation is a ``StageImpl`` subclass registered under a name. Tests run against every name in
``GPU_AUG_IMPL`` (default ``cpu_ref``, the Ultralytics CPU transforms themselves, so the suite passes on a fresh
checkout as a self-consistency check). A stage an implementation does not override raises ``NotImplementedError`` and
the tests for it are skipped for that implementation, so stages can land one at a time.

To plug in a GPU implementation, add a module under ``tests/adapters/`` (imported automatically) or name a
module in ``GPU_AUG_PLUGINS``, subclass ``StageImpl``, override the stages you have and decorate it with
``@register("name")``. All batch methods take lists so an implementation can stack them into one GPU batch.

Inputs are canonical numpy ``Sample`` objects from the CPU path (decoded with OpenCV), so a stage's comparison is
never polluted by an upstream difference. Outputs may be numpy or torch (any device), HWC or CHW, BGR or RGB, any
supported box format: set the ``Sample`` flags accordingly and the harness converts.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Callable

from .params import FlipParams, FormatParams, HSVParams, MixUpParams, Mosaic4Params, PerspectiveParams, PipelineParams
from .samples import Formatted, Sample

STAGES = ("decode", "letterbox", "mosaic4", "perspective", "mixup", "hsv", "flip", "format", "pipeline")


class StageImpl:
    """Interface of an augmentation implementation under test. Override what exists; leave the rest.

    Matched-parameter methods receive the exact parameters the CPU reference used and must reproduce its output.
    ``*_random`` methods draw their own parameters (for example from a CUDA generator) and are compared by
    distribution only (``test_statistical.py``).
    """

    name = "base"

    def __init__(self, device: str = "cpu"):
        self.device = device

    # Matched parameters -----------------------------------------------------------------------------------------

    def decode(self, data: list[bytes]) -> list[Sample]:
        """Decode JPEG bytes. Boxes are ignored (return empty ones); only the image is compared."""
        raise NotImplementedError

    def letterbox(self, samples: list[Sample], new_shape: tuple[int, int], scaleup: bool = True) -> list[Sample]:
        """``LetterBox``: resize keeping aspect ratio, centre pad with 114, shift boxes."""
        raise NotImplementedError

    def mosaic4(self, groups: list[list[Sample]], params: list[Mosaic4Params], imgsz: int) -> list[Sample]:
        """``Mosaic._mosaic4``: 2x2 tiles (base first) on a (2*imgsz)^2 canvas filled with 114, clip, drop empty."""
        raise NotImplementedError

    def perspective(self, samples: list[Sample], params: list[PerspectiveParams]) -> list[Sample]:
        """``RandomPerspective``: warp (border 114), transform boxes, clip, ``box_candidates`` filter."""
        raise NotImplementedError

    def mixup(self, pairs: list[tuple[Sample, Sample]], params: list[MixUpParams]) -> list[Sample]:
        """``MixUp``: blend ``(a * r + b * (1 - r)).astype(uint8)``, concatenate boxes of a then b."""
        raise NotImplementedError

    def hsv(self, samples: list[Sample], params: list[HSVParams]) -> list[Sample]:
        """``RandomHSV`` with the given gains."""
        raise NotImplementedError

    def flip(self, samples: list[Sample], params: list[FlipParams]) -> list[Sample]:
        """``RandomFlip`` vertical then horizontal."""
        raise NotImplementedError

    def format(self, samples: list[Sample], params: list[FormatParams]) -> list[Formatted]:
        """``Format``: CHW, channel reversal when ``swap``, boxes to normalized ``xywh``."""
        raise NotImplementedError

    def pipeline(self, pool: list[Sample], params: list[PipelineParams], hyp, imgsz: int) -> list[Formatted]:
        """Full training samples per ``PipelineParams``, i.e. ``v8_transforms`` + ``Format``.

        Pool indexes in the parameters name the images. This is the end-to-end parity point: what the model trains on.
        """
        raise NotImplementedError

    # Own randomness (statistical comparison) -------------------------------------------------------------------

    def perspective_random(self, samples: list[Sample], hyp, border: tuple[int, int], seed: int) -> list[Sample]:
        raise NotImplementedError

    def mosaic4_random(self, groups: list[list[Sample]], imgsz: int, seed: int) -> list[Sample]:
        raise NotImplementedError

    def mixup_random(self, pairs: list[tuple[Sample, Sample]], seed: int) -> list[Sample]:
        raise NotImplementedError

    def hsv_random(self, samples: list[Sample], hyp, seed: int) -> list[Sample]:
        raise NotImplementedError

    def flip_random(self, samples: list[Sample], hyp, seed: int) -> list[Sample]:
        raise NotImplementedError

    def draw_params(self, bases: list[int], pool_size: int, hyp, imgsz: int, seed: int) -> list[PipelineParams]:
        """The implementation's own parameter sampler, expressed as ``PipelineParams`` (one per entry of ``bases``).

        Pool indexes (mosaic tiles, MixUp partner) must be in ``[0, pool_size)``. Compared by distribution against
        Ultralytics' draws (``test_statistical.py::test_param_distributions``), no images involved.
        """
        raise NotImplementedError

    def pipeline_random(self, pool: list[Sample], bases: list[int], hyp, imgsz: int, seed: int) -> list[Formatted]:
        """One training sample per entry of ``bases`` (pool index of the base image), drawing everything itself."""
        raise NotImplementedError


_REGISTRY: dict[str, type[StageImpl]] = {}
_LOADED = False


def register(name: str) -> Callable[[type[StageImpl]], type[StageImpl]]:
    """Class decorator registering a ``StageImpl`` under ``name``."""

    def deco(cls: type[StageImpl]) -> type[StageImpl]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"implementation name {name!r} already registered by {_REGISTRY[name].__module__}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def load_plugins(extra: list[str] | None = None) -> None:
    """Import every module of ``tests.adapters`` and any extra plugin modules (idempotent)."""
    global _LOADED
    if not _LOADED:
        from . import adapters

        for info in pkgutil.iter_modules(adapters.__path__):
            importlib.import_module(f"{adapters.__name__}.{info.name}")
        _LOADED = True
    for module in extra or []:
        importlib.import_module(module)


def available() -> list[str]:
    """Registered implementation names."""
    load_plugins()
    return sorted(_REGISTRY)


def get_impl(name: str, device: str = "cpu") -> StageImpl:
    """Instantiate the implementation registered as ``name``."""
    load_plugins()
    if name not in _REGISTRY:
        raise KeyError(f"unknown implementation {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](device=device)


def implements(impl: StageImpl, method: str) -> bool:
    """True when ``impl`` overrides ``method`` of ``StageImpl``."""
    return getattr(type(impl), method, None) is not getattr(StageImpl, method, None)
