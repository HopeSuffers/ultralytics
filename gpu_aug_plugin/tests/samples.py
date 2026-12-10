# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Sample containers exchanged with stage implementations, dataset loading, and conversions.

Two containers cross the adapter boundary:

- ``Sample``: an image plus its boxes between loading and ``Format`` (what every augmentation stage consumes and
  produces). Implementations may return numpy arrays or torch tensors on any device, HWC or CHW, BGR or RGB, boxes in
  ``xyxy`` or ``xywh``, absolute or normalized: the flags on the container say which, and ``canonical()`` turns any of
  them into the one form the comparisons use (numpy, HWC, BGR, uint8, ``xyxy`` pixel boxes, ``cls`` shape (N, 1)).
- ``Formatted``: one training sample as ``Format`` hands it to ``collate_fn`` (CHW image tensor, ``xywh`` normalized
  boxes, ``cls`` (N, 1)), the point where the GPU pipeline must reproduce what the trainer used to receive.
"""

from __future__ import annotations

import os
import random
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def to_numpy(x: Any) -> np.ndarray:
    """Return ``x`` (numpy array, torch tensor on any device, or sequence) as a numpy array."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


@dataclass
class Sample:
    """An image with box labels as it travels between augmentation stages.

    Attributes:
        img: Image as ``np.ndarray`` or ``torch.Tensor``, laid out per ``layout`` with channels per ``channels``.
        bboxes: Boxes (N, 4) in ``bbox_format``; absolute pixels unless ``normalized``.
        cls: Class ids, shape (N,) or (N, 1).
        bbox_format: ``"xyxy"`` or ``"xywh"`` (center x, center y, width, height).
        normalized: True when box coordinates are divided by image width and height.
        channels: ``"bgr"`` (OpenCV, what Ultralytics uses before ``Format``) or ``"rgb"``.
        layout: ``"hwc"`` or ``"chw"``.
        im_file: Source image path (informational).
        ori_shape: Original (h, w) of the source image before any resize.
        meta: Free-form extras an implementation wants to expose (ignored by comparisons).
    """

    img: Any
    bboxes: Any
    cls: Any
    bbox_format: str = "xyxy"
    normalized: bool = False
    channels: str = "bgr"
    layout: str = "hwc"
    im_file: str = ""
    ori_shape: tuple[int, int] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def hw(self) -> tuple[int, int]:
        """Image (height, width)."""
        shape = tuple(self.img.shape)
        return (shape[0], shape[1]) if self.layout == "hwc" else (shape[1], shape[2])

    def canonical(self) -> Sample:
        """Return a copy in comparison form: numpy HWC BGR, ``xyxy`` pixel boxes as float32, ``cls`` (N, 1)."""
        img = to_numpy(self.img)
        if img.ndim == 2:
            img = img[..., None] if self.layout == "hwc" else img[None]
        if self.layout == "chw":
            img = img.transpose(1, 2, 0)
        if self.channels == "rgb" and img.shape[2] == 3:
            img = img[..., ::-1]
        h, w = img.shape[:2]
        boxes = to_numpy(self.bboxes).astype(np.float32).reshape(-1, 4)
        if self.bbox_format == "xywh":
            boxes = xywh_to_xyxy(boxes)
        elif self.bbox_format != "xyxy":
            raise ValueError(f"unsupported bbox_format {self.bbox_format!r}")
        if self.normalized:
            boxes = boxes * np.array([w, h, w, h], dtype=np.float32)
        cls = to_numpy(self.cls).astype(np.float32).reshape(-1, 1)
        return Sample(
            img=np.ascontiguousarray(img),
            bboxes=boxes,
            cls=cls,
            bbox_format="xyxy",
            normalized=False,
            channels="bgr",
            layout="hwc",
            im_file=self.im_file,
            ori_shape=self.ori_shape,
            meta=dict(self.meta),
        )

    def copy(self) -> Sample:
        """Deep copy (numpy arrays and tensors included)."""
        return deepcopy(self)


@dataclass
class Formatted:
    """One training sample in ``Format`` output form, ready for ``collate_fn``.

    Attributes:
        img: CHW image, uint8 (0-255) or floating point (0-1, as after the trainer's ``/ 255``), numpy or torch.
        bboxes: Boxes (N, 4) ``xywh`` normalized to the image size.
        cls: Class ids (N, 1) or (N,).
        im_file: Source image path of the base sample (informational).
        meta: Free-form extras (ignored by comparisons).
    """

    img: Any
    bboxes: Any
    cls: Any
    im_file: str = ""
    meta: dict = field(default_factory=dict)

    def canonical(self) -> Formatted:
        """Return a copy with numpy CHW uint8 image (floats rescaled and rounded), float32 boxes, ``cls`` (N, 1)."""
        img = to_numpy(self.img)
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(np.rint(img.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
        return Formatted(
            img=np.ascontiguousarray(img),
            bboxes=to_numpy(self.bboxes).astype(np.float32).reshape(-1, 4),
            cls=to_numpy(self.cls).astype(np.float32).reshape(-1, 1),
            im_file=self.im_file,
            meta=dict(self.meta),
        )

    def as_pixel_sample(self) -> Sample:
        """View as a canonical ``Sample`` (HWC, ``xyxy`` pixels); channel order is kept as ``Format`` produced it."""
        c = self.canonical()
        return Sample(
            img=np.ascontiguousarray(c.img.transpose(1, 2, 0)),
            bboxes=c.bboxes,
            cls=c.cls,
            bbox_format="xywh",
            normalized=True,
            im_file=self.im_file,
        ).canonical()


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert (N, 4) center-size boxes to corner boxes."""
    out = np.empty_like(boxes)
    half_w, half_h = boxes[:, 2] / 2, boxes[:, 3] / 2
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


# Conversions to and from the label dictionaries Ultralytics' transforms operate on ------------------------------------


def to_labels(sample: Sample) -> dict:
    """Build the label dict ``YOLODataset.get_image_and_label`` would hand to the transforms for ``sample``.

    Images are copied, so transforms that write in place (``RandomHSV``) never touch the caller's sample. A numpy BGR
    HWC sample keeps its exact box representation, so dataset samples reach Ultralytics bit-identical to training.
    """
    from ultralytics.utils.instance import Instances

    s = sample
    if not (isinstance(s.img, np.ndarray) and s.layout == "hwc" and s.channels == "bgr"):
        s = s.canonical()
    img = np.ascontiguousarray(s.img).copy()
    h, w = img.shape[:2]
    bboxes = to_numpy(s.bboxes).astype(np.float32).reshape(-1, 4).copy()
    cls = to_numpy(s.cls).astype(np.float32).reshape(-1, 1).copy()
    ori = tuple(s.ori_shape) if s.ori_shape else (h, w)
    return {
        "im_file": s.im_file,
        "ori_shape": ori,
        "resized_shape": (h, w),
        "ratio_pad": (h / ori[0], w / ori[1]),
        "img": img,
        "cls": cls,
        "instances": Instances(
            bboxes,
            np.zeros((0, 1000, 2), dtype=np.float32),
            None,
            bbox_format=s.bbox_format,
            normalized=s.normalized,
        ),
    }


def from_labels(labels: dict) -> Sample:
    """Turn an Ultralytics label dict (after any transform before ``Format``) into a ``Sample``."""
    inst = labels["instances"]
    return Sample(
        img=labels["img"],
        bboxes=inst.bboxes.copy(),
        cls=np.asarray(labels["cls"]).copy(),
        bbox_format=inst._bboxes.format,
        normalized=bool(inst.normalized),
        im_file=labels.get("im_file", ""),
        ori_shape=labels.get("ori_shape"),
    )


def from_formatted_labels(labels: dict) -> Formatted:
    """Turn ``Format``'s output dict into a ``Formatted``."""
    return Formatted(img=labels["img"], bboxes=labels["bboxes"], cls=labels["cls"], im_file=labels.get("im_file", ""))


# Dataset access -----------------------------------------------------------------------------------------------------


@dataclass
class DatasetItem:
    """One dataset image: raw JPEG bytes plus the labels exactly as Ultralytics parses them."""

    im_file: str
    data: bytes
    labels: np.ndarray  # (N, 5) float32: cls, x, y, w, h normalized (verify_image_label output)

    def decode_reference(self) -> np.ndarray:
        """Decode like ``ultralytics.utils.patches.imread`` (``cv2.imdecode`` of the file bytes, BGR)."""
        img = cv2.imdecode(np.frombuffer(self.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot decode {self.im_file}")
        return img

    def load_sample(self, imgsz: int) -> Sample:
        """Return the sample ``BaseDataset.load_image`` + ``get_image_and_label`` produce in training (rect_mode)."""
        img = self.decode_reference()
        return load_resize_reference(img, self.labels, imgsz, self.im_file)


def load_resize_reference(img: np.ndarray, labels: np.ndarray, imgsz: int, im_file: str = "") -> Sample:
    """Apply ``BaseDataset.load_image``'s training resize (long side to ``imgsz``, INTER_LINEAR) to a decoded image."""
    import math

    h0, w0 = img.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        w, h = (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 2:
        img = img[..., None]
    return Sample(
        img=img,
        bboxes=labels[:, 1:5].copy(),
        cls=labels[:, 0:1].copy(),
        bbox_format="xywh",
        normalized=True,
        im_file=im_file,
        ori_shape=(h0, w0),
    )


def list_images(root: Path, split: str) -> list[Path]:
    """Sorted image files of ``root/split/images``."""
    from ultralytics.data.utils import IMG_FORMATS

    image_dir = root / split / "images"
    with os.scandir(image_dir) as it:
        files = [Path(e.path) for e in it if e.is_file() and e.name.rsplit(".", 1)[-1].lower() in IMG_FORMATS]
    return sorted(files)


def parse_label_file(lb_file: str | Path) -> np.ndarray:
    """Parse a YOLO detection label file exactly like ``verify_image_label`` (8.4.9) does, read-only.

    ``verify_image_label`` itself is avoided on purpose: on a JPEG without end marker it rewrites the image file, and
    the harness must never modify the dataset.
    """
    from ultralytics.utils.ops import segments2boxes

    lb_file = str(lb_file)
    if not os.path.isfile(lb_file):
        return np.zeros((0, 5), dtype=np.float32)
    with open(lb_file, encoding="utf-8") as f:
        lb = [x.split() for x in f.read().strip().splitlines() if len(x)]
        if any(len(x) > 6 for x in lb):  # segment labels: boxes come from the polygons
            classes = np.array([x[0] for x in lb], dtype=np.float32)
            segments = [np.array(x[1:], dtype=np.float32).reshape(-1, 2) for x in lb]
            lb = np.concatenate((classes.reshape(-1, 1), segments2boxes(segments)), 1)
        lb = np.array(lb, dtype=np.float32)
    if nl := len(lb):
        _, i = np.unique(lb, axis=0, return_index=True)
        if len(i) < nl:  # duplicate rows are removed (and reordered) like in training
            lb = lb[i]
    else:
        lb = np.zeros((0, 5), dtype=np.float32)
    return lb[:, :5]


def read_item(im_file: Path) -> DatasetItem:
    """Read an image's bytes and its labels as Ultralytics parses them."""
    from ultralytics.data.utils import img2label_paths

    lb_file = img2label_paths([str(im_file)])[0]
    return DatasetItem(im_file=str(im_file), data=Path(im_file).read_bytes(), labels=parse_label_file(lb_file))


def select_items(root: Path, split: str, n: int, seed: int, want_empty: bool = True) -> list[DatasetItem]:
    """Pick ``n`` deterministic dataset items: labelled ones, plus one without labels when ``want_empty`` finds one."""
    from ultralytics.data.utils import img2label_paths

    files = list_images(root, split)
    if not files:
        raise FileNotFoundError(f"no images under {root / split / 'images'}")
    rng = random.Random(seed)
    order = rng.sample(range(len(files)), k=min(len(files), 4000))
    labelled, empty = [], None
    for i in order:
        lb = Path(img2label_paths([str(files[i])])[0])
        size = lb.stat().st_size if lb.exists() else 0
        if size > 0 and len(labelled) < n:
            labelled.append(files[i])
        elif size == 0 and empty is None:
            empty = files[i]
        if len(labelled) >= n and (empty is not None or not want_empty):
            break
    chosen = labelled[: n - 1] + [empty] if (want_empty and empty is not None and n > 1) else labelled[:n]
    return [read_item(f) for f in chosen]


def crop_sample(sample: Sample, h: int, w: int) -> Sample:
    """Crop a canonical-form-convertible sample to its top-left (h, w) region, clipping boxes (for odd shapes)."""
    c = sample.canonical()
    img = c.img[:h, :w].copy()
    boxes = c.bboxes.copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
    return replace(c, img=img, bboxes=boxes[keep], cls=c.cls[keep], ori_shape=(h, w))
