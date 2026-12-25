"""The recursion on its branch limits: X = +-1, X3 = +-0.5, Z = +-0.15 and the others, against ``pdi.f`` (#1644).

``tests/fixture/palmer_ties/pdi_ties.json`` holds short Z sequences that fall exactly on a limit and what NCEI's
public program gives for them (``scripts/record_palmer_tie_sequences.py``). The 344 divisions never land on one.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from climate_indices.drought import palmer
from climate_indices.drought._palmer_duration import DurationFactors
from climate_indices.drought._palmer_pdi import PdiDurationFactors
from tests import conftest

_RECORD = json.loads((Path(__file__).parent / "fixture/palmer_ties/pdi_ties.json").read_text())
_SEQUENCES = _RECORD["sequences"]
_ATOL = 1e-12
_MONTHS = 72  # the record of the pdi.f runs: Z is 0 after a sequence


def _indices(z: list[float] | np.ndarray) -> dict[str, np.ndarray]:
    factors = DurationFactors.from_defaults()
    padded = np.zeros(_MONTHS)
    padded[: len(z)] = z
    result = palmer._pdi_recursion(
        padded.reshape(-1, 12, 1),
        PdiDurationFactors.from_fitted(factors.wetm, factors.wetb, factors.drym, factors.dryb),
    )
    return {name: getattr(result, name).reshape(-1)[: len(z)] for name in ("pdsi", "phdi", "pmdi")}


def _land_on(z: list[float], month: int, value: float) -> np.ndarray:
    """``z`` with one month moved by at most a few rounding steps, so that the library's PDSI there is ``value``."""
    moved = np.array(z)
    for _ in range(100):
        found = _indices(moved)["pdsi"][month]
        if found == value:
            return moved
        moved[month] = np.nextafter(moved[month], np.inf if found < value else -np.inf)
    raise AssertionError(f"no Z near {z[month]} gives {value}")


@pytest.fixture(params=["python", "rust"])
def backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(palmer, "_native", conftest.import_native() if request.param == "rust" else None)
    return request.param


@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("name", _SEQUENCES)
def test_recursion_takes_the_side_of_each_limit_that_pdi_f_takes(name: str) -> None:
    sequence = _SEQUENCES[name]
    z = sequence["z"]
    if name.startswith("x3_reaches_0.5"):
        # 33 months of decay end a few rounding steps apart, because the library stores 0.897 as 2.691/3
        month = int(np.argmin(np.abs(np.abs(sequence["pdsi"]) - 0.5)))
        moved = _land_on(z, month, float(np.copysign(0.5, z[0])))
        assert abs(moved[month] - z[month]) < 1e-14
        z = moved
    for index, values in _indices(z).items():
        np.testing.assert_allclose(
            values, sequence[index], rtol=0, atol=_ATOL, err_msg=f"{sequence['settles']}: {index}"
        )


@pytest.mark.parametrize("suffix", ["", "_reversed"])
@pytest.mark.parametrize(
    ("on", "beside"),
    [
        ("x1_reaches_1", "x1_just_below_1"),
        ("z_is_0.15_in_a_wet_spell", "z_just_below_0.15"),
        ("x3_reaches_0.5", "x3_just_above_0.5"),
    ],
)
def test_one_rounding_step_in_z_changes_the_indices_at_a_limit(on: str, beside: str, suffix: str) -> None:
    """Guard of the fixture: a sequence that gives the same indices on both sides of a limit tests nothing."""
    first, second = _SEQUENCES[on + suffix], _SEQUENCES[beside + suffix]
    np.testing.assert_allclose(first["z"], second["z"], rtol=0, atol=1e-14)
    assert max(np.abs(np.array(first[index]) - second[index]).max() for index in ("pdsi", "phdi", "pmdi")) > 0.05
