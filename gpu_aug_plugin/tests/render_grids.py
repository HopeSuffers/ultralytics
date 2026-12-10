# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Render CPU-vs-implementation image grids with boxes drawn, for a human to inspect.

For every matched-parameter case of the chosen stages it writes one JPEG: the CPU reference (green boxes), the
implementation under test (magenta boxes) and an amplified absolute difference (both box sets), plus a row of
full-resolution zooms around reference boxes. ``index.html`` in the output folder shows them all with their metrics.

Run from a work copy with ``GPU_AUG_DATASET`` set (no install needed)::

    PYTHONPATH=$PWD python3 -m tests.render_grids --impl cpu_ref
    PYTHONPATH=$PWD python3 -m tests.render_grids --impl gpu --stages perspective,pipeline --out ~/grids/x

The output folder must lie outside any git work copy (default ``~/gpu-aug-grids/<impl>-<timestamp>``): dataset
images never go into git.
"""

from __future__ import annotations

import argparse
import html
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np

from . import cases as C
from . import config
from .compare import compare_formatted, compare_samples
from .registry import STAGES, get_impl, implements, load_plugins
from .samples import Formatted, Sample, select_items

REF_COLOR, CAND_COLOR = (0, 220, 0), (255, 0, 255)  # BGR green, magenta


def inside_git_worktree(path: Path) -> Path | None:
    """Return the enclosing git work copy root of ``path``, or None."""
    p = path.resolve()
    for parent in [p, *p.parents]:
        if (parent / ".git").exists():
            return parent
    return None


def _pixel(sample: Sample | Formatted) -> Sample:
    """Canonical HWC BGR sample with xyxy pixel boxes (``Format`` output is flipped back to BGR when swapped)."""
    if isinstance(sample, Formatted):
        s = sample.as_pixel_sample()
        swapped = sample.meta.get("swap", True)
        if swapped:
            s.img = np.ascontiguousarray(s.img[..., ::-1])
        return s
    return sample.canonical()


def draw_boxes(img: np.ndarray, boxes: np.ndarray, color, scale: float, thickness: int = 2) -> np.ndarray:
    for x1, y1, x2, y2 in boxes * scale:
        cv2.rectangle(img, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness)
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def diff_panel(a: np.ndarray, b: np.ndarray, gain: float) -> np.ndarray:
    if a.shape != b.shape:
        out = np.zeros_like(a)
        cv2.putText(out, f"shape mismatch {b.shape}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        return out
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1)
    return cv2.applyColorMap(np.clip(d * gain, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def zooms(r: Sample, c: Sample, n: int, tile: int = 200) -> np.ndarray | None:
    """Pairs of full-resolution crops (reference | candidate) around up to ``n`` reference boxes, ``tile`` px each.

    The crop is 1.8x the box (at least 24 px) so its edges and both box outlines stay visible; pixels are enlarged
    with nearest-neighbour sampling to show resampling differences.
    """
    if not len(r.bboxes) or r.img.shape != c.img.shape:
        return None
    h, w = r.hw
    tiles = []
    for x1, y1, x2, y2 in r.bboxes[:n]:
        crop = int(min(max(24, 1.8 * max(x2 - x1, y2 - y1)), h, w))
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        x0, y0 = int(np.clip(cx - crop // 2, 0, w - crop)), int(np.clip(cy - crop // 2, 0, h - crop))
        up = tile / crop
        pair = []
        for s, color in ((r, REF_COLOR), (c, CAND_COLOR)):
            t = cv2.resize(s.img[y0 : y0 + crop, x0 : x0 + crop], (tile, tile), interpolation=cv2.INTER_NEAREST)
            b = s.bboxes - np.array([x0, y0, x0, y0], np.float32)
            pair.append(draw_boxes(t.copy(), b, color, up, 1))
        tiles.append(np.concatenate([pair[0], np.full((tile, 4, 3), 255, np.uint8), pair[1]], 1))
        tiles.append(np.full((tile, 12, 3), 40, np.uint8))
    return np.concatenate(tiles[:-1], 1)


def render_case(case, out, max_side: int, gain: float) -> tuple[np.ndarray, str]:
    """Compose the grid image for one case; return it and a one-line metrics summary."""
    r, c = _pixel(case.ref), _pixel(out)
    if isinstance(case.ref, Formatted):
        rep = compare_formatted(case.ref, out, case.stage, case.borderline)
    else:
        rep = compare_samples(case.ref, out, case.stage, case.borderline, check_boxes=case.stage != "decode")
    scale = min(1.0, max_side / max(r.hw))
    size = (int(r.hw[1] * scale), int(r.hw[0] * scale))
    pr = draw_boxes(cv2.resize(r.img, size, interpolation=cv2.INTER_AREA), r.bboxes, REF_COLOR, scale)
    pc_img = c.img if c.img.shape == r.img.shape else cv2.resize(c.img, (r.hw[1], r.hw[0]))
    pc = draw_boxes(cv2.resize(pc_img, size, interpolation=cv2.INTER_AREA), c.bboxes, CAND_COLOR, scale)
    pd = cv2.resize(diff_panel(r.img, c.img, gain), size, interpolation=cv2.INTER_AREA)
    pd = draw_boxes(draw_boxes(pd, r.bboxes, REF_COLOR, scale, 1), c.bboxes, CAND_COLOR, scale, 1)
    label(pr, f"CPU reference  {len(r.bboxes)} boxes")
    label(pc, f"{out.meta.get('impl', 'candidate')}  {len(c.bboxes)} boxes")
    label(pd, f"|diff| x{gain:g}")
    sep = np.full((size[1], 6, 3), 255, np.uint8)
    grid = np.concatenate([pr, sep, pc, sep, pd], 1)
    z = zooms(r, c, n=4)
    if z is not None:
        z = z[:, : grid.shape[1]]
        z = np.pad(z, ((6, 0), (0, grid.shape[1] - z.shape[1]), (0, 0)), constant_values=255)
        grid = np.concatenate([grid, z], 0)
    status = "OK" if rep.ok else "FAIL"
    metrics = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in rep.metrics.items())
    summary = f"{status} {metrics}" + ("" if rep.ok else " | " + "; ".join(rep.failures))
    return grid, summary


def run_stage(impl, stage: str, cases: list) -> list:
    """Call the implementation for one stage's cases (same calling convention as the tests)."""
    if stage == "decode":
        return impl.decode([c.inputs for c in cases])
    if stage == "letterbox":
        return [impl.letterbox([c.inputs], *c.params)[0] for c in cases]
    if stage == "mosaic4":
        return impl.mosaic4([c.inputs for c in cases], [c.params for c in cases], config.imgsz())
    if stage == "pipeline":
        return [impl.pipeline(c.inputs, [c.params], c.extra["hyp"], config.imgsz())[0] for c in cases]
    return getattr(impl, stage)([c.inputs for c in cases], [c.params for c in cases])


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--impl", default=config.impl_names()[0], help="registered implementation (default GPU_AUG_IMPL)")
    ap.add_argument("--stages", default="mosaic4,perspective,mixup,hsv,flip,pipeline", help=f"subset of {STAGES}")
    ap.add_argument("--out", type=Path, default=None, help="output folder (outside git)")
    ap.add_argument("--n", type=int, default=config.n_samples(), help="dataset samples (GPU_AUG_NSAMPLES)")
    ap.add_argument("--pipeline-cases", type=int, default=6, help="captured end-to-end draws (train variant)")
    ap.add_argument("--max-side", type=int, default=1024, help="panel size in pixels")
    ap.add_argument("--gain", type=float, default=8.0, help="difference amplification")
    args = ap.parse_args(argv)

    load_plugins(config.plugin_modules())
    impl = get_impl(args.impl, device=config.device())
    out_dir = args.out or config.grids_dir() / f"{args.impl}-{time.strftime('%Y%m%d-%H%M%S')}"
    repo = inside_git_worktree(out_dir.parent if not out_dir.exists() else out_dir)
    if repo is not None:
        raise SystemExit(f"refusing to write images inside git work copy {repo}; choose --out elsewhere")
    out_dir.mkdir(parents=True, exist_ok=True)

    hyp, imgsz, seed = config.hyp(), config.imgsz(), config.seed()
    if config.dataset_root() is None:
        raise SystemExit("set GPU_AUG_DATASET to a YOLO dataset root (<split>/images, <split>/labels)")
    items = select_items(config.dataset_root(), config.dataset_split(), args.n, seed)
    samples = [it.load_sample(imgsz) for it in items]
    builders = {
        "decode": lambda: C.decode_cases(items),
        "letterbox": lambda: C.letterbox_cases(samples, imgsz),
        "mosaic4": lambda: C.mosaic4_cases(samples, imgsz, seed),
        "perspective": lambda: C.perspective_cases(samples, hyp, imgsz, seed),
        "mixup": lambda: C.mixup_cases(samples, hyp, imgsz, seed),
        "hsv": lambda: C.hsv_cases(samples, hyp, seed),
        "flip": lambda: C.flip_cases(samples),
        "format": lambda: C.format_cases(samples, hyp, imgsz, seed),
        "pipeline": lambda: C.pipeline_cases(samples, hyp, imgsz, seed, args.pipeline_cases),
    }
    rows = []
    for stage in [s.strip() for s in args.stages.split(",") if s.strip()]:
        if stage not in builders:
            raise SystemExit(f"unknown stage {stage!r}; choose from {STAGES}")
        if not implements(impl, stage):
            rows.append((stage, None, f"{impl.name} does not implement {stage}"))
            continue
        cases = builders[stage]()
        outs = run_stage(impl, stage, cases)
        for case, out in zip(cases, outs):
            out.meta.setdefault("impl", impl.name)
            if isinstance(case.ref, Formatted):
                out.meta.setdefault("swap", case.params.format.swap)
                case.ref.meta.setdefault("swap", case.params.format.swap)
            grid, summary = render_case(case, out, args.max_side, args.gain)
            name = f"{stage}__{case.id}.jpg"
            cv2.imwrite(str(out_dir / name), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows.append((stage, name, summary))
            print(f"{stage:12s} {case.id:28s} {summary[:160]}")

    body = [
        f"<h1>GPU augmentation parity: {html.escape(impl.name)} vs Ultralytics CPU</h1>",
        f"<p>imgsz {imgsz}, seed {seed}, dataset {html.escape(str(config.dataset_root()))}. Green: CPU reference "
        "boxes. Magenta: implementation boxes. Third panel: amplified |difference|. Bottom row: full-resolution "
        "zooms around reference boxes (CPU | implementation).</p>",
    ]
    for stage, name, summary in rows:
        cls = "ok" if summary.startswith("OK") else "fail"
        body.append(f"<h3 class='{cls}'>{html.escape(stage)} {html.escape(name or '')}</h3>")
        body.append(f"<p class='{cls}'>{html.escape(summary)}</p>")
        if name:
            body.append(f"<a href='{name}'><img src='{name}' loading='lazy'></a>")
    (out_dir / "index.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>gpu-aug grids</title><style>"
        "body{font:14px sans-serif;margin:20px;background:#fafafa}img{max-width:100%;border:1px solid #ccc}"
        ".fail{color:#b00020}.ok{color:#1b5e20}</style>" + "\n".join(body),
        encoding="utf-8",
    )
    print(f"wrote {len([r for r in rows if r[1]])} grids to {out_dir}/index.html")
    return out_dir


if __name__ == "__main__":
    main()
