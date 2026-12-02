"""Helpers shared by the comparator adapter tests (REFIMPL-14, issue 1616)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "intercomparison"))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_inputs(fixtures: Path, case: str) -> dict[str, tuple[list[str], np.ndarray]]:
    request = contract.read_request(fixtures / case / "request.json")
    series = {}
    for name, entry in request["inputs"].items():
        times, values = contract.read_entry_series(fixtures / case, entry, name)
        series[name] = (times, np.asarray(values))
    return series


def read_expected(fixtures: Path, case: str) -> tuple[dict[str, Any], list[str], np.ndarray]:
    """The frozen result of one case, with its output hash verified."""
    directory = fixtures / case / "expected"
    result = contract.read_result(directory / "result.json")
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(directory, entry, name)
    return result, times, np.asarray(values)


def check_monthly_input_rules(check_inputs: Callable[..., list[str]]) -> None:
    """The input rules of an SPI and SPEI adapter: the index's inputs, one monthly axis, and one declared unit."""
    months = [f"2000-{m:02d}" for m in range(1, 13)]
    assert check_inputs("spi", {"precip": months}, {"precip": "mm"}) == months
    both = {"precip": months, "pet": months}
    assert check_inputs("spei", both, {"precip": "mm", "pet": "mm"}) == months
    with pytest.raises(contract.ContractError, match="takes the inputs"):
        check_inputs("spei", {"precip": months}, {"precip": "mm"})
    with pytest.raises(contract.ContractError, match="share one time axis"):
        check_inputs("spei", {"precip": months, "pet": months[1:]}, {"precip": "mm", "pet": "mm"})
    with pytest.raises(contract.ContractError, match="same units"):
        check_inputs("spei", both, {"precip": "mm", "pet": "inch"})
    for invalid_unit in (None, " ", 1):
        with pytest.raises(contract.ContractError, match="same units"):
            check_inputs("spei", both, {"precip": invalid_unit, "pet": invalid_unit})
    for not_monthly in ([f"2000-01-{d:02d}" for d in range(1, 8)], ["2000-01", "2000-03"]):
        with pytest.raises(contract.ContractError, match="consecutive calendar months"):
            check_inputs("spi", {"precip": not_monthly}, {"precip": "mm"})


def needs_adapter_env(adapter_dir: Path) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        not (adapter_dir / ".venv").is_dir() or shutil.which("uv") is None,
        reason=f"the adapter environment is not built (see {adapter_dir / 'README.md'})",
    )


def run_adapter(adapter_dir: Path, request: Path, out: Path) -> subprocess.CompletedProcess[str]:
    """Run the pinned adapter in its locked environment, without checking the exit status."""
    command = ["uv", "run", "--locked", "--offline", "--project", str(adapter_dir), "python"]
    command += [str(adapter_dir / "adapter.py"), "run", str(request), str(out)]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def rerun_case(adapter_dir: Path, case: str, out: Path) -> tuple[np.ndarray, np.ndarray]:
    """Rerun one fixture, check everything but the values against the frozen result, and return (rerun, frozen).

    The values are not compared by hash: another platform can change last bits, so each test sets its own bound.
    """
    done = run_adapter(adapter_dir, adapter_dir / "fixtures" / case / "request.json", out)
    assert done.returncode == 0, done.stderr
    frozen_result, frozen_times, frozen = read_expected(adapter_dir / "fixtures", case)
    result = contract.read_result(out / "result.json")
    for key in ("version", "effective_method", "warnings"):
        assert result[key] == frozen_result[key], key
    # the lock pins the packages, not the Python patch release
    assert {**result["software"], "python": None} == {**frozen_result["software"], "python": None}
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(out, entry, name)
    assert times == frozen_times
    return np.asarray(values), frozen
