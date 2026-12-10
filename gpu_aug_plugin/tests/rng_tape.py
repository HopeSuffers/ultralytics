# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Record and replay every random draw Ultralytics' augmentation code makes.

``ultralytics.data.augment`` draws from the module-level ``random`` and from ``np.random``. Inside ``tape(...)`` both
names in that module are swapped for proxies:

- ``record`` mode forwards each call to the real generator and logs ``(function, args, value)``;
- ``replay`` mode returns the logged values in order instead of drawing, and fails loudly if the code asks for a
  different function than the tape holds or draws more often than recorded.

Replay is how drawn parameters are *injected* into Ultralytics' unmodified transforms: the CPU reference output for a
given parameter set is the real transform run against a tape built from those parameters.
"""

from __future__ import annotations

import contextlib
import copy
import random as _random
from dataclasses import dataclass, field
from typing import Any

import numpy as _np


class TapeError(AssertionError):
    """The code under replay drew differently from the tape (other function, extra or missing draws)."""


@dataclass
class Draw:
    """One random draw: the module (``random`` or ``np.random``), function name, arguments and returned value."""

    module: str
    fn: str
    args: tuple
    kwargs: dict
    value: Any

    def key(self) -> str:
        return f"{self.module}.{self.fn}"


@dataclass
class Tape:
    """An ordered list of draws plus a replay cursor."""

    draws: list[Draw] = field(default_factory=list)
    cursor: int = 0

    def remaining(self) -> list[Draw]:
        return self.draws[self.cursor :]

    def summary(self) -> list[str]:
        return [f"{d.key()}{d.args} -> {d.value!r}" for d in self.draws]


class _RngProxy:
    """Stand-in for ``random`` or ``np.random`` that records or replays calls."""

    def __init__(self, module_name: str, real: Any, tape: Tape, mode: str):
        self._module_name = module_name
        self._real = real
        self._tape = tape
        self._mode = mode

    def __getattr__(self, name: str):
        real_attr = getattr(self._real, name)
        if not callable(real_attr) or isinstance(real_attr, type):
            return real_attr

        def call(*args, **kwargs):
            if self._mode == "record":
                value = real_attr(*args, **kwargs)
                self._tape.draws.append(Draw(self._module_name, name, args, kwargs, copy.deepcopy(value)))
                return value
            tape = self._tape
            if tape.cursor >= len(tape.draws):
                raise TapeError(f"extra draw {self._module_name}.{name}{args}: tape exhausted after {tape.cursor}")
            draw = tape.draws[tape.cursor]
            if draw.module != self._module_name or draw.fn != name:
                raise TapeError(
                    f"draw #{tape.cursor}: code called {self._module_name}.{name}{args}, tape holds {draw.key()}"
                )
            tape.cursor += 1
            return copy.deepcopy(draw.value)

        return call


class _NumpyProxy:
    """Stand-in for the ``np`` name: everything is numpy except ``np.random``."""

    def __init__(self, random_proxy: _RngProxy):
        self.random = random_proxy

    def __getattr__(self, name: str):
        return getattr(_np, name)


@contextlib.contextmanager
def tape(mode: str, recorded: Tape | None = None, strict_end: bool = True):
    """Patch ``ultralytics.data.augment`` to record into or replay from a ``Tape``.

    Args:
        mode: ``"record"`` or ``"replay"``.
        recorded: Tape to replay (``replay``) or to append to (``record``; a fresh one when None).
        strict_end: In replay mode, fail if draws remain unconsumed when the block exits.

    Yields:
        (Tape): The tape being recorded or replayed.
    """
    from ultralytics.data import augment

    assert mode in {"record", "replay"}, mode
    t = recorded if recorded is not None else Tape()
    if mode == "replay":
        t.cursor = 0
    old_random, old_np = augment.random, augment.np
    augment.random = _RngProxy("random", _random, t, mode)
    augment.np = _NumpyProxy(_RngProxy("np.random", _np.random, t, mode))
    try:
        yield t
    finally:
        augment.random, augment.np = old_random, old_np
    if mode == "replay" and strict_end and t.cursor != len(t.draws):
        raise TapeError(f"replay consumed {t.cursor} of {len(t.draws)} draws: {t.summary()[t.cursor :]}")


def seed_all(seed: int) -> None:
    """Seed the generators Ultralytics' augmentation draws from."""
    _random.seed(seed)
    _np.random.seed(seed)


class TapeReader:
    """Sequential reader used to decode a recorded tape into typed parameters."""

    def __init__(self, t: Tape):
        self.draws = t.draws
        self.i = 0

    def take(self, key: str) -> Draw:
        if self.i >= len(self.draws):
            raise TapeError(f"tape ended, expected {key}")
        d = self.draws[self.i]
        if d.key() != key:
            raise TapeError(f"draw #{self.i}: expected {key}, tape holds {d.key()}{d.args}")
        self.i += 1
        return d

    def done(self) -> bool:
        return self.i >= len(self.draws)


class TapeWriter:
    """Builds a tape from typed parameters (the inverse of ``TapeReader``)."""

    def __init__(self):
        self.tape = Tape()

    def add(self, key: str, value: Any, *args) -> TapeWriter:
        module, fn = key.rsplit(".", 1)
        self.tape.draws.append(Draw(module, fn, tuple(args), {}, value))
        return self
