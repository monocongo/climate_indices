"""The post hoc variants of JonKing93/pdsi: the upstream edit, the inputs, and what the stored record supports."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "intercomparison/studies/palmer-jonking93-variants"


def _load():
    sys.path.insert(0, str(STUDY))
    try:
        spec = importlib.util.spec_from_file_location("jonking93_variants", STUDY / "variants.py")
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(STUDY))


variants = _load()


def test_loss_edit_floors_the_recorded_loss_and_needs_exactly_one_line():
    source = "        r(m,:) = rs + ru;\n        losses(m,:) = es + eu;\n    end\n"
    assert variants.floor_loss(source) == source.replace("es + eu", "es + max(eu, 0)")
    for changed in (source.replace("es + eu", "es+eu"), source + source):
        with pytest.raises(SystemExit, match="soilMoisture.m"):
            variants.floor_loss(changed)


def test_pins_are_those_of_the_registered_recipe():
    recorded = json.loads((ROOT / "intercomparison/studies/refimpl-31-palmer/results/inputs.json").read_text())
    registered = recorded["runs"]["jonking93"]
    assert variants.pins() == (registered["upstream_commit"], registered["image"])


def test_each_run_has_its_own_scratch_directory(tmp_path, monkeypatch):
    used = []

    def document(archive, *, work):
        assert work.is_dir()
        used.append(work)

    monkeypatch.setattr(variants, "HERE", tmp_path)
    monkeypatch.setattr(variants, "variants_document", document)
    monkeypatch.setattr(variants.matched, "write_record", lambda path, content, *, allow_dirty: content())
    monkeypatch.setattr(variants.structlog, "configure", lambda **_: None)  # it would leak into other tests
    (tmp_path / "work").mkdir()
    for _ in range(2):
        variants.main(["--inputs", str(tmp_path)])
    assert used[0] != used[1]
    assert list((tmp_path / "work").iterdir()) == []


@pytest.mark.parametrize(
    ("variant", "switches", "source"),
    [
        ("as_published", set(), "upstream"),
        ("loss_floored", set(), "floored"),
        ("monthly_t", {"JK_MONTHLY_T=1"}, "upstream"),
        ("one_run", {"JK_ONE_RUN=1"}, "upstream"),
        ("all_three", {"JK_MONTHLY_T=1", "JK_ONE_RUN=1"}, "floored"),
    ],
)
def test_each_variant_runs_its_source_with_its_switches(variant, switches, source, tmp_path, monkeypatch):
    def octave(command, **_):
        flags = list(zip(command, command[1:], strict=False))
        assert {value for flag, value in flags if flag == "--env"} == switches
        assert ("--volume", f"{tmp_path / source}:/work/upstream:ro") in flags
        for name in ("X", "Z"):
            np.savetxt(tmp_path / f"out-ncei-{variant}" / f"supplied_pe_{name}.txt", np.zeros((2, 3)))
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(variants.subprocess, "run", octave)
    monkeypatch.setattr(variants.os, "getuid", lambda: 1, raising=False)  # absent on Windows
    monkeypatch.setattr(variants.os, "getgid", lambda: 1, raising=False)
    pdsi, z = variants.run_octave(tmp_path, inputs="ncei", variant=variant, image="image")
    assert pdsi.shape == z.shape == (2, 3)
    # the driver reads the same names
    driver = (variants.RECIPE / "jk_run_all.m").read_text()
    assert all(f"getenv('{switch.removesuffix('=1')}')" in driver for switch in switches)


def test_written_inputs_keep_whole_years_and_every_digit(tmp_path):
    # jk_run_all.m reads one row per division and one column per month
    precips = np.linspace(0.1, 3.0, 52).reshape(2, 26) / 3
    pet, awc = precips[::-1] / 7, np.array([6.1, 4.3])
    assert variants.write_inputs(tmp_path, precips=precips, pet=pet, awc=awc) == 24
    np.testing.assert_array_equal(np.loadtxt(tmp_path / "precip_in.txt", ndmin=2), precips[:, :24])
    np.testing.assert_array_equal(np.loadtxt(tmp_path / "pet_in.txt", ndmin=2), pet[:, :24])
    np.testing.assert_array_equal(np.loadtxt(tmp_path / "awc.txt"), awc)


def test_measures_give_the_category_shares_only_when_asked():
    # -1.996 is in another class than -2.00 until it is rounded; a Z of zero gives a PDSI of zero by the library's rules
    pdsi, z, reference = (np.zeros((2, 24)) for _ in range(3))
    pdsi[0, 0], reference[0, 0] = -1.996, -2.0
    found = variants.measures(pdsi, z, reference, categories=True)
    one_month_off = pytest.approx(47 / 48, abs=1e-6)
    assert found["own_recursion"]["same_category"] == {"as_computed": one_month_off, "after_rounding": 1.0}
    assert found["library_recursion"]["same_category"] == {
        "as_computed": one_month_off,
        "after_rounding": one_month_off,
    }
    without = variants.measures(pdsi, z, reference, categories=False)
    assert without == {
        name: {key: value for key, value in run.items() if key != "same_category"} for name, run in found.items()
    }


@pytest.fixture(scope="module")
def record():
    return json.loads(variants.RECORD.read_text())


def test_unpatched_run_reproduces_the_registered_one(record):
    assert record["environment"]["git_dirty"] is False
    registered = json.loads((ROOT / "intercomparison/studies/refimpl-31-palmer/results/exploratory.json").read_text())[
        "library-python/pdsi vs jonking93"
    ]["pdsi"]
    found = record["registered_inputs"]["as_published"]["own_recursion"]
    assert found["median_division_mae"] == pytest.approx(registered["median_mae"], abs=1e-6)
    assert found["max_abs"] == pytest.approx(registered["max_d"], abs=1e-6)


def test_the_unfloored_loss_accounts_for_the_largest_differences(record):
    runs = record["registered_inputs"]
    assert set(runs) == set(variants.VARIANTS)
    largest = {name: run["library_recursion"]["max_abs"] for name, run in runs.items()}
    assert largest["as_published"] > 30
    assert largest["loss_floored"] < 10
    assert largest["all_three"] == min(largest.values())
    assert runs["all_three"]["library_recursion"]["divisions_over_5"] == 0
