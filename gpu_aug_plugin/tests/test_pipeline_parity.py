# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""End-to-end parity: one training sample through every stage with the CPU's exact draws.

Covers the plain training draws of the reference run (mosaic always, MixUp at 0.15), forced MixUp, and the
close_mosaic phase (letterbox instead of mosaic, no MixUp) of the last epochs. The output is compared in ``Format``
form, i.e. exactly what ``collate_fn`` stacks and the trainer feeds the model.
"""

from __future__ import annotations

from .cases import need, run
from .compare import assert_ok, compare_formatted


def test_pipeline(impl, stage_cases, imgsz):
    need(impl, "pipeline")
    cases = stage_cases("pipeline")
    by_hyp = {}
    for c in cases:
        by_hyp.setdefault(id(c.extra["hyp"]), []).append(c)
    reports = []
    for group in by_hyp.values():
        hyp = group[0].extra["hyp"]
        outs = run(impl, "pipeline", group[0].inputs, [c.params for c in group], hyp, imgsz)
        assert len(outs) == len(group)
        for c, o in zip(group, outs):
            rep = compare_formatted(c.ref, o, "pipeline", borderline=c.borderline)
            rep.name = f"pipeline[{c.id}]"
            reports.append(rep)
    assert_ok(reports)


def test_pipeline_cases_cover_branches(stage_cases):
    """The captured cases exercise mosaic, no-mosaic, MixUp, both flip outcomes (guards the case selection)."""
    params = [c.params for c in stage_cases("pipeline")]
    assert any(p.main.use_mosaic for p in params)
    assert any(not p.main.use_mosaic for p in params)
    assert any(p.use_mixup for p in params)
    assert any(not p.use_mixup for p in params)
    assert len({p.flip.lr for p in params}) == 2
