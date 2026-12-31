"""Trace the library's ``pdi.f`` recursion month by month, and run copies of it with one rule changed.

``tests/test_palmer_literature.py`` and ``intercomparison/studies/palmer-matched-inputs`` use these tools on
the standard Palmer path. They are what remains of ``characterize_palmer_recursion_divergence.py`` (#1631),
which compared that recursion with the one ``scpdsi()`` used before #1765. The comparison and its record
(``docs/research/reference-papers/palmer-recursion-divergence.md``) can be reproduced at the ``v3.4.1`` tag.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

import climate_indices
from climate_indices.drought import _palmer_pdi
from climate_indices.drought._palmer_pdi import PdiDurationFactors

DISAGREE = 1e-9
_PDI_STATEMENTS = ("_statement_170", "_statement_180", "_statement_190", "_statement_200", "_statement_210")


def run_pdi(z: np.ndarray, factors: PdiDurationFactors) -> _palmer_pdi.PdiResult:
    return _palmer_pdi.calculate(z.reshape(-1, 12, 1), factors)


def trace_pdi(z: np.ndarray, factors: PdiDurationFactors) -> tuple[_palmer_pdi.PdiResult, list[dict[str, Any]]]:
    """Run pdi.f and record, per month, the pre-state, the post-state and the statements entered.

    The statement functions and ``_advance_month`` are wrapped for the duration of the
    call and restored afterwards; the recursion itself is unchanged.
    """
    originals = {name: getattr(_palmer_pdi, name) for name in (*_PDI_STATEMENTS, "_advance_month")}
    entered: list[str] = []
    rows: list[dict[str, Any]] = []

    def make(name: str) -> Callable[..., Any]:
        def wrapper(*args: Any) -> Any:
            active = args[-1]
            if bool(np.any(active)):
                entered.append(name.removeprefix("_statement_"))
            return originals[name](*args)

        return wrapper

    def advance(fac: Any, state: Any, year: int, month: int, active: np.ndarray | None = None) -> None:
        entered.clear()
        pre = (float(state.pro[0]), float(state.x3[0]))
        originals["_advance_month"](fac, state, year, month, active)
        rows.append(
            {
                "pre_pro": pre[0],
                "pre_x3": pre[1],
                "post": (
                    float(state.px1[year, month, 0]),
                    float(state.px2[year, month, 0]),
                    float(state.px3[year, month, 0]),
                    float(state.ppr[year, month, 0]),
                ),
                "branch": tuple(entered),
            }
        )

    try:
        for name in _PDI_STATEMENTS:
            setattr(_palmer_pdi, name, make(name))
        _palmer_pdi._advance_month = advance  # type: ignore[assignment]
        result = run_pdi(z, factors)
    finally:
        for name, fn in originals.items():
            setattr(_palmer_pdi, name, fn)
    return result, rows


# Each rule: (old text, new text, expected occurrences) edits of the module's source.
MECHANISMS: dict[str, list[tuple[str, str, int]]] = {
    # a spell is established at 0.5 (Wells et al. 2004, p. 2337), not at Palmer's 1.0
    "E": [
        ("(state.px1[y, m] >= 1)", "(state.px1[y, m] >= 0.5)", 1),
        ("(state.px2[y, m] <= -1)", "(state.px2[y, m] <= -0.5)", 1),
    ],
    # X2 is updated, not set to zero, in the month X1 establishes a wet spell
    "C": [
        (
            "state.px2[y, m] = np.where(active & ~branch1, px2_new, state.px2[y, m])",
            "state.px2[y, m] = np.where(active, px2_new, state.px2[y, m])",
            1,
        ),
    ],
    # the end of the record writes the last k8max months held back and not only the k8 still open, as in pdi.f and in the
    # library before #1665. k8max is the length of the last run of held-back months; settling a spell does not reset it.
    # Each month keeps its own PMDI, unlike before #1666
    "F": [
        ("    k8: np.ndarray\n", "    k8: np.ndarray\n    k8max: np.ndarray\n", 1),
        (
            "        k8=np.zeros((n_cells,), dtype=int),\n",
            "        k8=np.zeros((n_cells,), dtype=int),\n        k8max=np.zeros((n_cells,), dtype=int),\n",
            1,
        ),
        (
            "        state.k8 = np.where(defer, state.k8 + 1, state.k8)\n",
            "        state.k8 = np.where(defer, state.k8 + 1, state.k8)\n"
            "        state.k8max = np.where(defer, state.k8, state.k8max)\n",
            1,
        ),
        ("if not np.any(state.k8 > 0):", "if not np.any(state.k8max > 0):", 1),
        ("max_pending = int(state.k8.max())", "max_pending = int(state.k8max.max())", 1),
        ("step = slot < state.k8\n", "step = slot < state.k8max\n", 1),
    ],
}


@lru_cache(maxsize=1)
def _pdi_source() -> str:
    """Read the ``_palmer_pdi`` source once so a mid-run edit cannot mix two versions.

    Refuses a symlink and any file outside the module's own package directory.
    """
    spec = _palmer_pdi.__spec__
    origin = spec.origin if spec is not None else None
    if origin is None or not Path(origin).is_file():
        raise RuntimeError(f"cannot read the _palmer_pdi source at {origin!r}")
    path = Path(origin)
    if path.is_symlink():
        raise RuntimeError(f"refusing to read the _palmer_pdi source through the symlink {path}")
    package = Path(climate_indices.__file__).resolve().parent
    if not path.resolve().is_relative_to(package):
        raise RuntimeError(f"the _palmer_pdi source at {path} is outside the package directory {package}")
    return path.read_text()


def build_pdi_variant(mechs: tuple[str, ...]) -> types.ModuleType:
    """An in-memory copy of ``_palmer_pdi`` with the named mechanisms switched."""
    source = _pdi_source()
    for mech in mechs:
        for old, new, expected in MECHANISMS[mech]:
            if source.count(old) != expected:
                raise RuntimeError(f"mechanism {mech}: expected {expected} of {old!r}, found {source.count(old)}")
            source = source.replace(old, new)
    name = "_palmer_pdi_variant_" + "_".join(mechs or ("none",))
    module = types.ModuleType(name)
    module.__file__ = f"<{name}>"
    sys.modules[name] = module
    try:
        # pi-lens-ignore: no-compile-call -- the source is the installed module's own text with literal edits
        exec(compile(source, module.__file__, "exec"), module.__dict__)  # nosec B102 - the library's own source, edited by literals
    finally:
        sys.modules.pop(name, None)
    return module
