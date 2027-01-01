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


def _load(name="variants"):
    sys.path.insert(0, str(STUDY))
    try:
        spec = importlib.util.spec_from_file_location(f"jonking93_{name}", STUDY / f"{name}.py")
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(STUDY))


variants = _load()
largest = _load("largest")
entry_point = _load("entry_point")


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


def test_octave_mounts_the_script_and_the_extra_directory_it_is_given(tmp_path, monkeypatch):
    commands = []

    def run(command, **_):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=len(commands) - 1, stderr="no such function")

    monkeypatch.setattr(variants.subprocess, "run", run)
    monkeypatch.setattr(variants.os, "getuid", lambda: 1, raising=False)  # absent on Windows
    monkeypatch.setattr(variants.os, "getgid", lambda: 1, raising=False)
    given = {"upstream": tmp_path / "up", "data": tmp_path / "data", "out": tmp_path / "out-x", "image": "image"}
    script = STUDY / "entry_point.m"
    variants.octave(script, **given, extra=tmp_path / "extra")
    flags = list(zip(commands[0], commands[0][1:], strict=False))
    assert ("--volume", f"{script}:/work/entry_point.m:ro") in flags
    assert ("--volume", f"{tmp_path / 'extra'}:/work/extra:ro") in flags
    assert commands[0][-1] == "/work/entry_point.m"
    with pytest.raises(SystemExit, match="out-x: octave failed\nno such function"):
        variants.octave(script, **given)
    assert not any(part.endswith("/work/extra:ro") for part in commands[1])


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


# the post hoc checks of issue 2050: where the largest difference comes from, and the package's own entry point


def _stages(**changed):
    """One division's stages, two years of zeros unless given."""
    shape = {stage: 12 if stage in largest.COEFFICIENTS else 24 for stage in largest.ORDER}
    return {stage: np.zeros(n) for stage, n in shape.items()} | {k: np.asarray(v, float) for k, v in changed.items()}


def test_parting_names_the_earliest_month_and_the_stages_over_the_limit_then():
    pr, z, delta = np.zeros(24), np.zeros(24), np.zeros(12)
    pr[3], z[[1, 3]], delta[11] = 0.01, [0.004, 2.0], -361.0  # 0.004 is under the monthly limit
    rows = {row["stage"]: row for row in largest.parting(_stages(), _stages(pr=pr, z=z, delta=delta))}
    assert (rows["z"]["over_limit"], rows["z"]["over_1e-6"], rows["z"]["first_over_limit"]) == (1, 2, "1895-04")
    assert rows["delta"]["calendar_months_over_limit"] == [12]
    assert rows["pdsi"]["first_over_limit"] is None
    assert largest.first_parting(list(rows.values())) == {"month": "1895-04", "stages": ["pr", "z"]}


def test_cafec_terms_give_the_departure_of_the_run_or_stop():
    stages = _stages(alpha=np.full(12, 0.5), delta=np.full(12, -2.0), pl=np.full(24, 0.1), d=np.full(24, 0.3))
    found = largest.cafec_terms(stages, precip=1.0, pet=1.0, month=13)
    assert found == {"evapotranspiration": 0.5, "recharge": 0.0, "runoff": 0.0, "loss": 0.2, "departure": 0.3}
    with pytest.raises(SystemExit, match="the run has 0.3"):
        largest.cafec_terms(stages, precip=2.0, pet=1.0, month=13)


def test_balance_averages_one_calendar_month(tmp_path):
    table = np.zeros((24, len(largest.BALANCE)))
    table[[11, 23], 0], table[23, 1], table[0, 0] = [-0.3, 0.1], 0.002, -1.0
    np.savetxt(tmp_path / "balance.txt", table)
    assert largest.balance(tmp_path / "balance.txt", 0)["delta"] == 0.0  # the package's rule without a potential loss
    found = largest.balance(tmp_path / "balance.txt", 11)
    assert found["delta"] == pytest.approx(-0.1 / 0.001)
    assert (found["years"], found["years_with_a_negative_loss"], found["years_with_a_potential_loss"]) == (2, 1, 1)
    assert found["months_with_a_negative_loss_in_all_calendar_months"] == 2


def test_the_copy_of_pdsi_needs_each_edited_text_once():
    source = "function[X, Xm, Z, PE] = pdsi(T)\nZ = K .* D;\n"
    edited = entry_point.with_stages(source)
    assert edited.startswith("function[X, Xm, Z, PE, stages] = pdsi_stages(T)\nZ = K .* D;\nstages = struct(")
    for changed in (source.replace(".*", "*"), source + source):
        with pytest.raises(SystemExit, match="pdsi.m has"):
            entry_point.with_stages(changed)


def test_entry_point_differences_use_the_limit_of_each_kind():
    k, z = np.zeros(12), np.zeros(24)
    k[4], z[14] = 0.001, 0.001
    found = entry_point.differences(_stages(), _stages(k=k, z=z))
    assert found["k"] == {"max_abs": 0.001, "where": 5, "over_1e-6": 1, "over_limit": 1}
    assert found["z"] == {"max_abs": 0.001, "where": "1896-03", "over_1e-6": 1, "over_limit": 0}


def test_entry_point_refuses_a_largest_difference_of_other_arrays(tmp_path, monkeypatch):
    monkeypatch.setattr(entry_point.rebuilt, "accept", lambda work: {"rebuilt_record_sha256": "a"})
    monkeypatch.setattr(entry_point.matched, "fixture", lambda name, divisions: np.zeros((len(divisions), 12)))
    found = {"arrays": {"rebuilt_record_sha256": "b"}, "largest": {"division": "3904"}}
    (tmp_path / largest.NAME).write_text(json.dumps(found))
    with pytest.raises(SystemExit, match="was not made from the arrays"):
        entry_point.document(tmp_path, tmp_path, tmp_path)


@pytest.fixture(scope="module")
def largest_record():
    return json.loads((STUDY / "results" / largest.NAME).read_text())


@pytest.fixture(scope="module")
def entry_record():
    return json.loads((STUDY / "results" / entry_point.NAME).read_text())


def test_the_post_hoc_records_are_clean_and_say_that_the_digest_was_not_reproduced(largest_record, entry_record):
    for record in (largest_record, entry_record):
        assert record["environment"]["git_dirty"] is False
        assert record["post_hoc"] is True
        assert record["arrays"]["stored_digest_reproduced"] is False
        assert record["limits"] == {"monthly": 0.005, "coefficient": 0.0005}
        assert variants.pins() == (record["upstream"]["commit"], record["upstream"]["image"])


def test_the_largest_difference_and_both_baselines_are_the_stored_ones(largest_record, record):
    stored = record["registered_inputs"]["as_published"]
    for name, baseline in largest_record["typical_difference"].items():
        assert baseline["median_division_mae"] == pytest.approx(stored[name]["median_division_mae"], abs=1e-6)
    month = largest_record["largest"]
    assert month["difference"] == pytest.approx(stored["own_recursion"]["max_abs"], abs=1e-6)
    assert month["difference"] == pytest.approx(month["library"]["pdsi"] - month["package"]["pdsi"], abs=2e-6)


def test_the_loss_term_makes_the_largest_difference(largest_record):
    month = largest_record["month"]
    library, package = (month["cafec_precipitation"][name] for name in ("library", "package"))
    gaps = {name: abs(package[name] - library[name]) for name in package if name != "departure"}
    assert max(gaps, key=gaps.get) == "loss"
    balance = largest_record["calibration_balance_in_that_calendar_month"]
    assert balance["package"]["mean_loss"] < 0 <= balance["package_loss_floored"]["mean_loss"]
    assert balance["package"]["delta"] == pytest.approx(month["delta"]["package"], rel=1e-6)
    assert largest_record["the_month_with_the_loss_floored"]["own_recursion"]["difference"] < 0.1
    assert all(largest_record["inputs"][name]["missing_or_negative"] == 0 for name in ("precips", "pet"))


def test_the_driver_repeats_the_entry_point_on_three_divisions(entry_record, largest_record):
    assert entry_record["arrays"] == largest_record["arrays"]
    assert len(entry_record["divisions"]) == 3
    assert {"0101", largest_record["largest"]["division"]} < set(entry_record["divisions"])
    assert entry_record["within_limits"] is True
    assert max(entry_record["largest"].values()) < 1e-6
