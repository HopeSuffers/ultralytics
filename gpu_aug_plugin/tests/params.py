# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Typed random parameters of each augmentation stage, and their mapping to Ultralytics' draw sequence.

Every class mirrors the draws one Ultralytics 8.4.9 transform makes, in the order it makes them, so that:

- ``from_reader`` decodes the parameters out of a recorded tape (what the CPU drew), and
- ``write`` appends the draws that make the unmodified transform use exactly these parameters (injection).

A GPU stage receives these objects and must apply the same geometry and colour change. Helpers such as
``PerspectiveParams.matrix`` reproduce Ultralytics' float32 math so implementations can reuse it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .rng_tape import Tape, TapeReader, TapeWriter


@dataclass
class Mosaic4Params:
    """Mosaic centre in the (2*imgsz, 2*imgsz) canvas; ``Mosaic._mosaic4`` draws ``yc`` first, then ``xc``."""

    xc: int
    yc: int

    @classmethod
    def from_reader(cls, r: TapeReader) -> Mosaic4Params:
        yc = int(r.take("random.uniform").value)
        xc = int(r.take("random.uniform").value)
        return cls(xc=xc, yc=yc)

    def write(self, w: TapeWriter) -> None:
        w.add("random.uniform", float(self.yc)).add("random.uniform", float(self.xc))


@dataclass
class PerspectiveParams:
    """The eight draws of ``RandomPerspective.affine_transform`` plus the context that shapes the warp.

    Attributes:
        perspective_x: ``P[2, 0]``, drawn in [-perspective, perspective].
        perspective_y: ``P[2, 1]``.
        angle: Rotation in degrees, drawn in [-degrees, degrees].
        scale: Scale factor, drawn in [1 - scale, 1 + scale].
        shear_x: x shear in degrees (``S[0, 1] = tan(shear_x)``).
        shear_y: y shear in degrees (``S[1, 0] = tan(shear_y)``).
        translate_x: Fraction in [0.5 - translate, 0.5 + translate]; ``T[0, 2] = translate_x * out_w``.
        translate_y: Fraction; ``T[1, 2] = translate_y * out_h``.
        border: ``(border_h, border_w)``; output size is ``(w + 2 * border_w, h + 2 * border_h)``. Mosaic output uses
            ``(-imgsz // 2, -imgsz // 2)``, letterboxed images ``(0, 0)``.
        perspective_mode: True when the ``perspective`` hyperparameter is non-zero: Ultralytics then warps with
            ``cv2.warpPerspective`` and divides box corners by the homogeneous coordinate; otherwise ``warpAffine``.
    """

    perspective_x: float
    perspective_y: float
    angle: float
    scale: float
    shear_x: float
    shear_y: float
    translate_x: float
    translate_y: float
    border: tuple[int, int] = (0, 0)
    perspective_mode: bool = True

    @classmethod
    def from_reader(cls, r: TapeReader, border: tuple[int, int], perspective_mode: bool) -> PerspectiveParams:
        v = [r.take("random.uniform").value for _ in range(8)]
        return cls(*v, border=tuple(border), perspective_mode=perspective_mode)

    def write(self, w: TapeWriter) -> None:
        for v in (
            self.perspective_x,
            self.perspective_y,
            self.angle,
            self.scale,
            self.shear_x,
            self.shear_y,
            self.translate_x,
            self.translate_y,
        ):
            w.add("random.uniform", float(v))

    def out_size(self, in_hw: tuple[int, int]) -> tuple[int, int]:
        """Output (w, h) for an input of (h, w), as ``RandomPerspective.size``."""
        return in_hw[1] + self.border[1] * 2, in_hw[0] + self.border[0] * 2

    def matrix(self, in_hw: tuple[int, int]) -> np.ndarray:
        """3x3 float32 matrix ``M = T @ S @ R @ P @ C`` exactly as ``RandomPerspective.affine_transform`` builds it."""
        import cv2

        out_w, out_h = self.out_size(in_hw)
        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -in_hw[1] / 2
        C[1, 2] = -in_hw[0] / 2
        P = np.eye(3, dtype=np.float32)
        P[2, 0] = self.perspective_x
        P[2, 1] = self.perspective_y
        R = np.eye(3, dtype=np.float32)
        R[:2] = cv2.getRotationMatrix2D(angle=self.angle, center=(0, 0), scale=self.scale)
        S = np.eye(3, dtype=np.float32)
        S[0, 1] = math.tan(self.shear_x * math.pi / 180)
        S[1, 0] = math.tan(self.shear_y * math.pi / 180)
        T = np.eye(3, dtype=np.float32)
        T[0, 2] = self.translate_x * out_w
        T[1, 2] = self.translate_y * out_h
        return T @ S @ R @ P @ C


@dataclass
class MixUpParams:
    """MixUp blend ratio ``r`` (``np.random.beta(32, 32)``): ``img = (img1 * r + img2 * (1 - r)).astype(uint8)``."""

    r: float

    @classmethod
    def from_reader(cls, r: TapeReader) -> MixUpParams:
        return cls(r=float(r.take("np.random.beta").value))

    def write(self, w: TapeWriter) -> None:
        w.add("np.random.beta", self.r, 32.0, 32.0)


@dataclass
class HSVParams:
    """``RandomHSV`` draw ``u`` in [-1, 1]^3 and the hyperparameter gains; the applied gains are ``u * gains_hyp``."""

    u: tuple[float, float, float]
    gains_hyp: tuple[float, float, float]

    @property
    def gains(self) -> np.ndarray:
        """Applied (hue, saturation, value) gains, float64 exactly as ``RandomHSV`` computes them."""
        return np.asarray(self.u, dtype=np.float64) * list(self.gains_hyp)

    def luts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The three uint8 lookup tables ``RandomHSV`` applies to OpenCV's H (0-179), S and V channels."""
        r = self.gains
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x + r[0] * 180) % 180).astype(np.uint8)
        lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(np.uint8)
        lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(np.uint8)
        lut_sat[0] = 0
        return lut_hue, lut_sat, lut_val

    @classmethod
    def from_reader(cls, r: TapeReader, gains_hyp: tuple[float, float, float]) -> HSVParams:
        u = r.take("np.random.uniform").value
        return cls(u=tuple(float(x) for x in u), gains_hyp=tuple(gains_hyp))

    def write(self, w: TapeWriter) -> None:
        w.add("np.random.uniform", np.asarray(self.u, dtype=np.float64), -1, 1, 3)


@dataclass
class FlipParams:
    """Flip decisions. Ultralytics applies the vertical flip (``flipud``) first, then the horizontal one."""

    ud: bool = False
    lr: bool = False

    @classmethod
    def from_reader(cls, r: TapeReader, p_ud: float, p_lr: float) -> FlipParams:
        ud = r.take("random.random").value < p_ud
        lr = r.take("random.random").value < p_lr
        return cls(ud=bool(ud), lr=bool(lr))

    def write(self, w: TapeWriter) -> None:
        # random.random() < p decides; 0.0 always passes for p > 0 and 1.0 never passes for p <= 1
        w.add("random.random", 0.0 if self.ud else 1.0).add("random.random", 0.0 if self.lr else 1.0)


@dataclass
class FormatParams:
    """``Format`` channel swap: ``swap`` is True when the image is reversed BGR->RGB (``uniform(0, 1) > bgr``)."""

    swap: bool = True

    @classmethod
    def from_reader(cls, r: TapeReader, bgr: float) -> FormatParams:
        return cls(swap=bool(r.take("random.uniform").value > bgr))

    def write(self, w: TapeWriter) -> None:
        w.add("random.uniform", 1.0 if self.swap else 0.0, 0, 1)


@dataclass
class ChainParams:
    """Draws of ``Compose([Mosaic, CopyPaste, RandomPerspective])`` for one base image.

    Attributes:
        base: Pool index of the base image.
        mosaic_gate: Raw ``uniform(0, 1)`` gate draw; mosaic is applied when ``mosaic_gate <= hyp.mosaic``.
        mosaic_indexes: Pool indexes of the three other mosaic tiles (``random.choices`` over the buffer).
        mosaic: Mosaic centre, or None when the gate skipped mosaic (then ``LetterBox`` + border (0, 0) apply).
        perspective: The affine draws.
    """

    base: int
    mosaic_gate: float
    mosaic_indexes: list[int] | None
    mosaic: Mosaic4Params | None
    perspective: PerspectiveParams

    @property
    def use_mosaic(self) -> bool:
        return self.mosaic is not None

    @classmethod
    def from_reader(cls, r: TapeReader, base: int, hyp, imgsz: int) -> ChainParams:
        gate = float(r.take("random.uniform").value)
        indexes = mosaic = None
        if not gate > hyp.mosaic:
            indexes = [int(i) for i in r.take("random.choices").value]
            mosaic = Mosaic4Params.from_reader(r)
        border = (-imgsz // 2, -imgsz // 2) if mosaic is not None else (0, 0)
        persp = PerspectiveParams.from_reader(r, border=border, perspective_mode=bool(hyp.perspective))
        return cls(base=base, mosaic_gate=gate, mosaic_indexes=indexes, mosaic=mosaic, perspective=persp)

    def write(self, w: TapeWriter) -> None:
        w.add("random.uniform", self.mosaic_gate, 0, 1)
        if self.mosaic is not None:
            w.add("random.choices", list(self.mosaic_indexes))
            self.mosaic.write(w)
        self.perspective.write(w)


@dataclass
class PipelineParams:
    """All draws of one training sample through ``v8_transforms`` + ``Format`` (detection, 8.4.9).

    Order: main chain, MixUp gate (+ partner index, partner chain, ratio), CutMix gate, HSV, vertical flip, horizontal
    flip, Format channel swap. ``mixup`` is None when the gate skipped MixUp; ``hsv`` is None when all HSV gains are 0.
    """

    main: ChainParams
    mixup_gate: float
    mixup_chain: ChainParams | None
    mixup: MixUpParams | None
    cutmix_gate: float
    hsv: HSVParams | None
    flip: FlipParams
    format: FormatParams
    extra: dict = field(default_factory=dict)

    @property
    def use_mixup(self) -> bool:
        return self.mixup is not None

    @classmethod
    def from_reader(cls, r: TapeReader, base: int, hyp, imgsz: int) -> PipelineParams:
        """Decode one training sample's draws from ``r`` (advances the reader past them)."""
        main = ChainParams.from_reader(r, base, hyp, imgsz)
        mixup_gate = float(r.take("random.uniform").value)
        mixup_chain = mixup = None
        if not mixup_gate > hyp.mixup:
            partner = int(r.take("random.randint").value)
            mixup_chain = ChainParams.from_reader(r, partner, hyp, imgsz)
            mixup = MixUpParams.from_reader(r)
        cutmix_gate = float(r.take("random.uniform").value)
        if not cutmix_gate > hyp.cutmix:
            raise NotImplementedError("CutMix is not part of the reference pipeline (cutmix=0.0)")
        gains = (hyp.hsv_h, hyp.hsv_s, hyp.hsv_v)
        hsv = HSVParams.from_reader(r, gains) if any(gains) else None
        flip = FlipParams.from_reader(r, hyp.flipud, hyp.fliplr)
        fmt = FormatParams.from_reader(r, hyp.bgr)
        return cls(main, mixup_gate, mixup_chain, mixup, cutmix_gate, hsv, flip, fmt)

    @classmethod
    def from_tape(cls, t: Tape, base: int, hyp, imgsz: int) -> PipelineParams:
        """Decode a tape holding exactly one training sample's draws."""
        r = TapeReader(t)
        params = cls.from_reader(r, base, hyp, imgsz)
        if not r.done():
            raise AssertionError(f"undecoded draws left: {[d.key() for d in r.draws[r.i :]]}")
        return params

    @classmethod
    def sequence_from_tape(cls, t: Tape, bases: list[int], hyp, imgsz: int) -> list[PipelineParams]:
        """Decode a tape recorded over consecutive training samples with the given base indexes."""
        r = TapeReader(t)
        out = [cls.from_reader(r, b, hyp, imgsz) for b in bases]
        if not r.done():
            raise AssertionError(f"undecoded draws left: {[d.key() for d in r.draws[r.i :]]}")
        return out

    def to_tape(self) -> Tape:
        w = TapeWriter()
        self.main.write(w)
        w.add("random.uniform", self.mixup_gate, 0, 1)
        if self.mixup is not None:
            w.add("random.randint", self.mixup_chain.base)
            self.mixup_chain.write(w)
            self.mixup.write(w)
        w.add("random.uniform", self.cutmix_gate, 0, 1)
        if self.hsv is not None:
            self.hsv.write(w)
        self.flip.write(w)
        self.format.write(w)
        return w.tape


def stage_tape(*params) -> Tape:
    """Tape for a single stage call (the ``write`` draws of each given parameter object, in order)."""
    w = TapeWriter()
    for p in params:
        p.write(w)
    return w.tape
