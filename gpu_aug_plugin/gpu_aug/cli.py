# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Command line of the package: ``python -m gpu_aug train|check [cfg=<file>.yaml] [key=value ...]``.

``train`` runs the pre-flight checks, then trains with stock Ultralytics and ``GPUAugTrainer``, like ``yolo train``
with the same arguments would with the CPU augmentation. ``check`` runs only the pre-flight checks. The arguments are
those of ``yolo train``: ``cfg=<file>.yaml`` loads a training cfg, later ``key=value`` pairs override it, and this
package's options (``gpu_aug``, ``val_loss``, ``gpu_aug_decode``) may appear in either.

The pre-flight checks refuse, before anything is trained or any GPU is touched:

- an Ultralytics other than the stock release the GPU pipeline reproduces (``gpu_aug.ULTRALYTICS_VERSION``);
- a scipy that does not import (Ultralytics needs it at the very end of training, for ``results.png``);
- an unknown setting or a wrong type (the same checks as ``yolo`` itself);
- augmentation settings the GPU pipeline does not reproduce (``check_gpu_aug_args``);
- a ``data=`` path that does not exist.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


class Refused(SystemExit):
    """A pre-flight refusal: exit code 1 after printing the reason."""


def fail(msg: str) -> None:
    """Print a refusal and exit 1."""
    print(f"\ngpu_aug REFUSED: {msg}\nNothing was started.\n", file=sys.stderr)
    raise Refused(1)


def parse(argv: list[str]) -> tuple[str, dict[str, Any]]:
    """Return the command and the merged training arguments of ``argv`` (cfg file first, then ``key=value`` pairs)."""
    from ultralytics.cfg import parse_key_value_pair
    from ultralytics.utils import YAML

    if not argv or argv[0] not in {"train", "check"}:
        fail("usage: python -m gpu_aug train|check [cfg=<file>.yaml] [key=value ...]")
    bad = [a for a in argv[1:] if "=" not in a]
    if bad:
        fail(f"arguments must be key=value, got {bad}")
    pairs = [parse_key_value_pair(a) for a in argv[1:]]
    overrides: dict[str, Any] = {}
    cfg_file = next((v for k, v in pairs if k == "cfg"), None)
    if cfg_file is not None:
        if not Path(str(cfg_file)).is_file():
            fail(f"cfg={cfg_file} does not exist")
        overrides.update({k: v for k, v in (YAML.load(cfg_file) or {}).items() if k != "cfg"})
        overrides["cfg"] = str(Path(cfg_file).resolve())
    overrides.update({k: v for k, v in pairs if k != "cfg"})
    if overrides.pop("mode", "train") != "train":
        fail("mode must be train: this package only changes training")
    return argv[0], overrides


def preflight(overrides: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Check the training arguments; return the resolved Ultralytics args and this package's options."""
    import ultralytics
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG_DICT

    from . import ULTRALYTICS_VERSION
    from .pipeline import check_gpu_aug_args
    from .trainer import pop_options

    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        fail(
            f"Python imported ultralytics {ultralytics.__version__} from {Path(ultralytics.__file__).parent}; the GPU "
            f"pipeline reproduces the augmentation of ultralytics {ULTRALYTICS_VERSION}. "
            f"Install it: pip install ultralytics=={ULTRALYTICS_VERSION}"
        )
    if (Path(ultralytics.__file__).parent / "data" / "gpu_augment").is_dir():
        fail(
            f"Python imported ultralytics from {Path(ultralytics.__file__).parent}, a fork with its own GPU augmentation; "
            "this package runs on stock Ultralytics (check PYTHONPATH)."
        )
    try:  # used at the end of training (results.png); a scipy built for numpy 1.x crashes there after all epochs
        from scipy.ndimage import gaussian_filter1d  # noqa: F401
    except ImportError as e:
        fail(
            f"scipy does not import ({e}); the training would crash at its very end. Install a numpy-2 compatible scipy."
        )

    rest = {k: v for k, v in overrides.items() if k != "cfg"}
    try:
        opts = pop_options(rest)
        args = get_cfg(DEFAULT_CFG_DICT, rest)  # same key and type checks as `yolo` itself
    except (SyntaxError, TypeError, ValueError, AssertionError) as e:
        fail(f"invalid setting in {overrides.get('cfg', 'the command line')} or the command line:\n{e}")
    try:
        check_gpu_aug_args(args)
    except ValueError as e:
        fail(str(e))
    data = str(args.data)
    if ("/" in data or "\\" in data) and not Path(data).is_file():
        fail(f"data={data} does not exist; use the absolute path of the dataset's data.yaml.")
    return args, opts


def summary(args: Any, opts: dict[str, Any], cfg: str | None) -> str:
    """Return the pre-flight summary block printed before training."""
    import ultralytics

    lines = [
        "gpu_aug pre-flight OK",
        f"  ultralytics {ultralytics.__version__} ({Path(ultralytics.__file__).parent})",
        f"  gpu_aug     {Path(__file__).resolve().parent}",
        f"  cfg         {cfg or '-'}",
        f"  data        {args.data}",
        f"  model       {args.model}  epochs {args.epochs}  batch {args.batch}  imgsz {args.imgsz}  device {args.device}",
        (
            f"  speed       compile={args.compile} val_loss={opts['val_loss']} deterministic={args.deterministic} "
            f"decode={opts['gpu_aug_decode']}"
        ),
        f"  output      project={args.project} name={args.name}",
    ]
    if args.compile in {False, None}:
        lines.append("  WARNING     compile is off: training is slower than with compile: max-autotune-no-cudagraphs")
    if args.deterministic:
        lines.append("  NOTE        deterministic=True: reproducible, but ~12% slower; use it only for A/B comparisons")
    return "\n".join(lines)


def train(overrides: dict[str, Any]):
    """Train with stock Ultralytics and ``GPUAugTrainer`` (what ``yolo train`` does with the same arguments)."""
    from ultralytics import YOLO
    from ultralytics.cfg import TASK2MODEL
    from ultralytics.utils import DEFAULT_CFG

    from .trainer import GPUAugTrainer

    kw = {k: v for k, v in overrides.items() if k != "cfg"}
    model = kw.pop("model", None) or DEFAULT_CFG.model or TASK2MODEL["detect"]
    task = kw.pop("task", None) or "detect"
    return YOLO(model, task=task).train(trainer=GPUAugTrainer, **kw)


def main(argv: list[str] | None = None) -> None:
    """Entry point of ``python -m gpu_aug``."""
    cmd, overrides = parse(sys.argv[1:] if argv is None else argv)
    args, opts = preflight(overrides)
    print(summary(args, opts, overrides.get("cfg")), flush=True)
    if cmd == "train":
        train(overrides)


if __name__ == "__main__":
    main()
