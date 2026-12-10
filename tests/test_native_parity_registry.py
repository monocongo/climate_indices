"""The consolidated cross-backend parity suite, driven by ``tests/parity_registry.py``.

Every ported kernel is registered once, with the Python entry point that reaches
it, the extension module its dispatch lives behind, and the input family its
values come from. These tests then cover, for the whole registry at once:

- value parity at ``rtol = atol = 1e-10`` with matching NaN positions, on a fixed
  sample per family;
- the same parity on Hypothesis draws that vary series length, NaN patterns,
  zero runs, extreme magnitudes, and the number of spatial cells, after each
  entry's input derivation (Palmer precipitation is gap-free and clipped to [5, 300]).
  ``fit_censored`` is the one entry that skips the draws, because random zero-heavy
  samples break its 1e-10 contract; its fixed-sample row still runs and its own
  module holds it to measured tolerances (`_NOT_PROPERTY_TESTED` below);
- the documented dispatch decision for the input kinds that stay on one path or
  the other;
- that the registry covers every kernel the extension exposes, and that
  ``docs/architecture.md`` publishes a tolerance row for every entry.

The per-family modules (``test_native_parity.py`` and its peers) keep the
targeted cases: fixtures against published references, error and warning
parity, and the boundary behavior of individual kernels.

Skipped when the extension is not built, unless ``CLIMATE_INDICES_REQUIRE_NATIVE=1``
is set, as in CI's native legs, where a missing extension is a collection error.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from scipy import special as scipy_special

from tests import conftest, parity_registry
from tests.parity_registry import ENTRIES, ROUTING, Entry, RoutingCase

native = conftest.import_native()

_ARCHITECTURE = Path(__file__).resolve().parents[1] / "docs" / "architecture.md"

_ENTRY_IDS = [entry.name for entry in ENTRIES]
_ROUTING_IDS = [case.name for case in ROUTING]


@pytest.mark.parametrize("entry", ENTRIES, ids=_ENTRY_IDS)
def test_entry_parity(monkeypatch: pytest.MonkeyPatch, entry: Entry) -> None:
    """Each registered entry reaches its kernels and matches Python on the family sample."""
    parity_registry.run_parity(monkeypatch, entry)


def test_direct_kernel_entries_run_under_a_blocking_warning_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undispatched entries never consult the warning policy, so its stop must not skip them (#1783)."""
    monkeypatch.setenv("CLIMATE_INDICES_REQUIRE_NATIVE", "1")  # a wrong stop fails instead of skipping
    direct = [entry for entry in ENTRIES if entry.dispatch is conftest.UNDISPATCHED]
    assert direct
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for entry in direct:
            parity_registry.run_parity(monkeypatch=monkeypatch, entry=entry)


@pytest.mark.parametrize(
    ("required", "outcome"),
    [(False, pytest.skip.Exception), (True, pytest.fail.Exception)],
    ids=["skips", "fails_when_native_is_required"],
)
def test_ks_entries_stop_visibly_under_a_scipy_special_policy(
    monkeypatch: pytest.MonkeyPatch, required: bool, outcome: type[BaseException]
) -> None:
    """The K-S guards also decline on SciPy's special-function policy, which no errstate can lift.

    Without the stop the entry fails as ``did not reach ['gamma_ks_statistics']``, the unnamed
    cause #1783 removes from the report.
    """
    conftest.import_native()
    if required:
        monkeypatch.setenv("CLIMATE_INDICES_REQUIRE_NATIVE", "1")
    else:
        monkeypatch.delenv("CLIMATE_INDICES_REQUIRE_NATIVE", raising=False)
    entry = next(entry for entry in ENTRIES if entry.name == "gamma_ks_statistics")
    with warnings.catch_warnings(), scipy_special.errstate(all="raise"):
        # an ambient `-W error::RuntimeWarning` would name the warning policy instead
        warnings.resetwarnings()
        with pytest.raises(outcome, match="SciPy special-function error policy"):
            parity_registry.run_parity(monkeypatch, entry)


def test_special_policy_stop_is_limited_to_the_ks_kernels() -> None:
    """Only the K-S kernels consult SciPy's policy, so every other entry must still run."""
    with warnings.catch_warnings(), scipy_special.errstate(all="raise"):
        warnings.resetwarnings()
        with conftest.native_errstate({"gamma_parameters"}):
            pass


def test_spatial_block_entries_return_a_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Spatial Block entry keeps its cells, so it runs the spatial path rather than a flattened series."""
    block = parity_registry.SAMPLES[parity_registry.BLOCK]
    for entry in (entry for entry in ENTRIES if entry.family == parity_registry.BLOCK):
        assert parity_registry.run_parity(monkeypatch, entry).rust.shape == block.shape, entry.name


# The censored fits solve an equation whose conditioning worsens as the fitted shape nears zero
# and as the censored share grows, so random zero-heavy draws break the 1e-10 contract: 5 of 21,600
# fits, about one 15-draw run in twelve. Their fixed-sample entry stays; tests in
# test_native_parity_distributions.py hold them to measured tolerances on seeded random blocks.
_NOT_PROPERTY_TESTED = frozenset({"fit_censored"})
# a stale name here would silently restore a flaky draw or drop an entry from both legs
assert not _NOT_PROPERTY_TESTED - {entry.name for entry in ENTRIES}
_PROPERTY_ENTRIES = [entry for entry in ENTRIES if entry.name not in _NOT_PROPERTY_TESTED]


@pytest.mark.parametrize("entry", _PROPERTY_ENTRIES, ids=[entry.name for entry in _PROPERTY_ENTRIES])
def test_entry_parity_under_property_draws(monkeypatch: pytest.MonkeyPatch, entry: Entry) -> None:
    """Each entry holds parity on its derived inputs from the family draws."""

    @hypothesis_settings(max_examples=15, deadline=None)
    @given(values=parity_registry.STRATEGIES[entry.family])
    def check(values) -> None:
        parity_registry.run_parity(monkeypatch, entry, values)

    check()


@pytest.mark.parametrize("case", ROUTING, ids=_ROUTING_IDS)
def test_routing_is_documented(monkeypatch: pytest.MonkeyPatch, case: RoutingCase) -> None:
    """A documented dispatch decision holds: the named kernels run, the others never do."""
    calls = parity_registry.routing_calls(monkeypatch, case)
    assert case.expected <= calls, f"{case.name}: {sorted(case.expected - calls)} did not run"
    assert not (case.forbidden & calls), f"{case.name}: {sorted(case.forbidden & calls)} ran anyway"


def test_strided_routing_keeps_input_noncontiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    """The public strided input reaches the PCI dispatch guard without being copied."""
    original = parity_registry.compute._native_pci

    def checked(values):
        assert not values.flags.c_contiguous
        return original(values)

    monkeypatch.setattr(parity_registry.compute, "_native_pci", checked)
    case = next(case for case in ROUTING if case.name == "strided")
    assert parity_registry.routing_calls(monkeypatch, case) == {"pci"}


def test_registry_covers_every_kernel() -> None:
    """The registry is the whole kernel surface: every function the extension exposes has an entry."""
    exposed = frozenset(name for name in dir(native) if not name.startswith("_")) - parity_registry.NON_KERNELS
    assert exposed == parity_registry.REGISTERED_KERNELS


def test_tolerance_table_publishes_every_entry() -> None:
    """The published tolerance table names every registered entry, so the registry cannot drift from it."""
    table = _ARCHITECTURE.read_text(encoding="utf-8").split("### Parity tolerance")[-1].split("\n## ")[0]
    rows = {match.group(1) for match in re.finditer(r"^\| `?([a-z0-9_]+)`? \|", table, re.MULTILINE)}
    assert set(_ENTRY_IDS) <= rows, f"missing tolerance rows: {sorted(set(_ENTRY_IDS) - rows)}"


def test_routing_table_publishes_every_case() -> None:
    """The published dispatch table and asserted routing cases agree in both directions."""
    table = _ARCHITECTURE.read_text(encoding="utf-8").split("### Dispatch routing")[-1].split("\n### ")[0]
    rows = {match.group(1) for match in re.finditer(r"^\| `?([a-z0-9_]+)`? \|", table, re.MULTILINE)}
    assert set(_ROUTING_IDS) == rows, (
        f"missing routing rows: {sorted(set(_ROUTING_IDS) - rows)}; "
        f"unregistered routing rows: {sorted(rows - set(_ROUTING_IDS))}"
    )
