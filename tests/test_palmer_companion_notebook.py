"""Run the companion notebook of the Palmer paper offline, and hold it to the study records.

The `notebooks` CI job runs the notebook with release 3.4.1 from PyPI. This test runs its cells with the current source.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
import re
import socket
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests import conftest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/palmer_paper_companion.ipynb"
DATA = ROOT / "notebooks/fixtures/palmer-division-0101"
STUDY = ROOT / "intercomparison/studies/palmer-matched-inputs"
ISOLATION = ROOT / "intercomparison/studies/refimpl-46-pdi-fidelity/results/isolation.json"
WORKED_EXAMPLES = ROOT / "docs/research/reference-papers/palmer-worked-examples.json"
INDEXES = ("pdsi", "phdi", "pmdi", "z_index")


def _cells(kind: str) -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == kind]


@pytest.fixture(scope="module")
def namespace() -> Any:
    """The names that the notebook leaves, after all its cells ran in order without the network.

    `_shown` is added: the value that each code cell displays, or None.
    """
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def reject_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("the companion notebook must not use the network")

    names: dict[str, Any] = {"__name__": "__palmer_companion_test__"}
    shown = []
    library_logger = logging.getLogger("climate_indices")
    level = library_logger.level
    with pytest.MonkeyPatch.context() as monkeypatch, conftest.preserved_logging_state():
        monkeypatch.setattr(socket.socket, "connect", reject_network)
        monkeypatch.setattr(socket, "create_connection", reject_network)
        monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
        monkeypatch.chdir(NOTEBOOK.parent)
        try:
            for source in _cells("code"):
                tree = ast.parse(source)
                last = tree.body.pop() if isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, NOTEBOOK.name, "exec"), names)
                shown.append(last and eval(compile(ast.Expression(last.value), NOTEBOOK.name, "eval"), names))
        finally:
            plt.close("all")
            library_logger.setLevel(level)
    return names | {"_shown": shown}


@pytest.mark.parametrize("name", ["division-0101.csv", "division-0101.provenance.json"])
def test_the_data_are_copies_of_the_study_extract(name):
    assert (DATA / name).read_bytes() == (STUDY / "results" / name).read_bytes()


def test_every_data_file_is_described():
    readme = (DATA / "README.md").read_text(encoding="utf-8")
    for path in DATA.iterdir():
        assert path.name == "README.md" or f"`{path.name}`" in readme
    source = json.loads((DATA / "division-0101.provenance.json").read_text(encoding="utf-8"))
    for origin in (source["source"], source["constants"]["source"]):
        assert origin["license"]
        assert origin["sha256"]
        assert origin["url"]


def test_evapotranspiration_is_that_of_the_study(namespace, monkeypatch):
    monkeypatch.setattr(sys, "path", [*sys.path])  # matched.py adds its own directories
    spec = importlib.util.spec_from_file_location("companion_matched", STUDY / "matched.py")
    assert spec is not None
    assert spec.loader is not None
    matched = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(matched)
    assert namespace["TOLERANCE"] == matched.PUBLISHED

    constants = namespace["constants"]
    names = ("under_layer_capacity_inches", "heat_index_exponent_b", "heat_index_h", "minus_tangent_of_latitude")
    # the record, and one series that reaches the three branches of the formula
    for temperature in (namespace["table"]["temperature"].to_numpy(), np.linspace(20.0, 95.0, 1583)):
        expected = matched.potential_evapotranspiration(
            temperature[np.newaxis], np.array([[constants[name] for name in names]])
        )
        found = namespace["potential_evapotranspiration"](temperature, namespace["time"], constants)
        np.testing.assert_allclose(found, expected[0], rtol=1e-12)


def test_the_indices_are_the_published_ones(namespace):
    table = np.genfromtxt(DATA / "division-0101.csv", delimiter=",", names=True)
    for name in INDEXES:
        computed = namespace["indices"][name].to_numpy()
        assert computed.size == 1583
        np.testing.assert_allclose(computed, table[name.removesuffix("_index")], rtol=0, atol=0.0051, err_msg=name)


def test_an_earlier_end_changes_the_last_nine_months_of_the_pdsi_only(namespace):
    shorter, indices = namespace["shorter"], namespace["indices"]
    assert str(shorter.time.to_numpy()[-1])[:7] == "2022-12"
    gaps = {name: np.abs(shorter[name].to_numpy() - indices[name].to_numpy()[: shorter.time.size]) for name in INDEXES}
    assert np.flatnonzero(gaps["pdsi"] > 0.0051).tolist() == list(range(1527, 1536))  # April to December 2022
    for name in INDEXES[1:]:
        assert gaps[name].max() < 1e-9
    np.testing.assert_allclose([shorter["pdsi"][1527], indices["pdsi"][1527]], [3.5862, 0.0], atol=1e-3)


def test_the_overwrite_is_that_of_the_worked_example(namespace):
    months = json.loads(WORKED_EXAMPLES.read_text(encoding="utf-8"))["end_of_record_overwrite"]["months"]
    table = namespace["overwrite"]
    columns = {
        "Z": "z",
        "PDSI, before the final write": "pdsi_before_final_write",
        "PDSI, old count": "pdsi_old_rule",
        "PDSI, corrected": "pdsi_library",
    }
    assert set(table.columns) == columns.keys()
    for column, key in columns.items():
        np.testing.assert_allclose(table[column], [month[key] for month in months], rtol=0, atol=1e-6)


def test_the_result_of_a_division_does_not_depend_on_the_others(namespace):
    assert namespace["independence"].keys() == {"reverse order", "two groups", "one at a time"}
    for differences in namespace["independence"].values():
        assert max(differences.values()) < 1e-9
    together = namespace["together"]
    np.testing.assert_allclose(together.pdsi.sel(division="0101"), namespace["indices"].pdsi, rtol=0, atol=1e-9)
    assert np.ptp(together.pdsi.to_numpy(), axis=1).max() > 1  # the divisions differ, so a mix-up would show


def test_other_calibration_years_change_the_pdsi(namespace):
    assert namespace["MY_YEARS"] == (1991, 2020)
    registered, mine = (namespace[name]["pdsi"].to_numpy() for name in ("indices", "mine"))
    assert np.isfinite(mine).all()
    assert [(values <= -2).sum() for values in (registered, mine)] == [292, 458]
    assert [(values >= 2).sum() for values in (registered, mine)] == [258, 180]


def test_the_stored_result_of_pdi_f_is_that_of_the_study():
    study = json.loads(ISOLATION.read_text(encoding="utf-8"))
    original, cleared = (
        study["one_process_vs_per_division"],
        study["variant_one_process_vs_original_per_division"]["clear-px2"],
    )
    rows = {}
    (text,) = (cell for cell in _cells("markdown") if "`PX2` cleared" in cell)
    assert "\n| | PDSI | PHDI | PMDI | Z-Index |\n" in text
    for cell in _cells("markdown"):
        for label, *values in re.findall(r"^\| ([^|]+?) \|" + r" ([\d.,]+) \|" * 4 + "$", cell, flags=re.MULTILINE):
            rows[label] = [float(value.replace(",", "")) for value in values]
    order = ("pdsi", "phdi", "pmdi", "z")
    assert rows == {
        "Months that differ, `pdi.f` as it is": [original[name]["months_over_tolerance"] for name in order],
        "Largest difference": [round(original[name]["max_abs"], 2) for name in order],
        "Months that differ, `PX2` cleared for each division": [
            cleared[name]["months_over_tolerance"] for name in order
        ],
    }
    assert f"on {study['divisions']} divisions, 1895 to 2022," in text
    assert f"There are {study['divisions'] * 128 * 12:,} months" in text
    assert study["tolerance"] == 1e-6
    assert "more than 0.000001 apart" in text


def test_the_stored_outputs_are_those_of_the_release():
    """The notebook is kept with its outputs, so that it can be read without a run."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert [cell["execution_count"] for cell in code] == list(range(1, len(code) + 1))
    outputs = json.dumps([cell["outputs"] for cell in code])
    assert "climate_indices 3.4.1" in outputs
    assert "e27bcd9a876d152bc6275bd92c6f976d0b40edc4" in outputs  # the commit of the tag v3.4.1
    assert "All checks passed." in outputs
    assert '"output_type": "error"' not in outputs


def test_the_stored_tables_are_those_that_the_cells_compute(namespace):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    compared = 0
    for cell, shown in zip(code, namespace["_shown"], strict=True):
        if not hasattr(shown, "columns") or len(shown) > 60:  # a long table is stored with its middle left out
            continue
        (html,) = ("".join(output["data"]["text/html"]) for output in cell["outputs"] if "data" in output)
        stored = re.findall(r"<td>([^<]*)</td>", html)
        for value, computed in zip(stored, shown.to_numpy(dtype=float).ravel(), strict=True):
            decimals = len(value.partition(".")[2])
            assert abs(float(value) - computed) <= (1.1 * 10**-decimals if decimals else 0), (value, computed)
        compared += 1
    assert compared == 5
