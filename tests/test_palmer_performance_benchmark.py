"""Offline checks for the measurement rules of the Palmer performance benchmark (REFIMPL-35)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from climate_indices.drought import palmer
from climate_indices.exceptions import ConvergenceError


@pytest.fixture
def bench(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "palmer_performance.py"
    spec = importlib.util.spec_from_file_location("palmer_performance_test", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _sample(wall, rss=1000, unit="KiB"):
    return {"wall_s": wall, "ru_maxrss_raw": rss, "ru_maxrss_unit": unit}


def test_summary_reports_median_min_max_and_throughput(bench):
    summary = bench.summarize([_sample(4.0, 1), _sample(1.0, 3), _sample(2.0, 2)], n_series=10, n_months=12)

    assert summary["median_s"] == 2.0
    assert summary["min_s"] == 1.0
    assert summary["max_s"] == 4.0
    assert summary["series_per_s"] == 5.0
    assert summary["cell_months_per_s"] == 60.0
    assert summary["peak_rss_bytes_max"] == 3 * 1024


def test_summary_refuses_fewer_than_three_repetitions(bench):
    samples = [_sample(1.0), _sample(2.0)]

    with pytest.raises(ValueError, match="at least 3"):
        bench.summarize(samples, n_series=1, n_months=12)


@pytest.mark.parametrize(("unit", "expected"), [("bytes", 100), ("KiB", 102400)])
def test_peak_rss_converts_the_platform_unit(bench, unit, expected):
    assert bench.rss_bytes(100, unit) == expected


@pytest.mark.parametrize(
    "candidate",
    [
        np.array([1.0, -2.0 + 1e-6, np.nan]),  # beyond rtol = atol = 1e-10
        np.array([1.0, -2.0, 0.0]),  # NaN position differs
        np.array([1.0, -2.0]),  # shape differs
    ],
)
def test_equivalence_gate_rejects_a_different_output(bench, candidate):
    assert not bench.equivalent(np.array([1.0, -2.0, np.nan]), candidate)


def test_equivalence_gate_rejects_a_sign_flip_inside_the_tolerance(bench):
    assert not bench.equivalent(np.array([1e-12]), np.array([-1e-12]))


def test_equivalence_gate_accepts_a_difference_inside_the_tolerance(bench):
    assert bench.equivalent(np.array([1.0, -2.0, np.nan]), np.array([1.0 + 1e-12, -2.0, np.nan]))


def test_a_row_that_fails_equivalence_reports_no_timing(bench):
    row = bench.finish_row({"name": "x"}, [_sample(1.0)] * 3, [True, False, True], n_series=1, n_months=12)

    assert row["equivalence_passed"] is False
    assert row["summary"] is None
    assert row["samples"] == [{"ru_maxrss_raw": 1000, "ru_maxrss_unit": "KiB"}] * 3  # no clock readings


def test_cell_digest_does_not_depend_on_the_block_partition(bench):
    block = np.arange(60, dtype=np.float64).reshape(3, 20, 1)
    block[0, 0, 0] = np.nan
    outputs = (block, -block)
    split = [tuple(a[:, index] for a in outputs) for index in np.array_split(np.arange(20), 3)]

    assert bench.cell_digest([outputs]) == bench.cell_digest(split)
    assert bench.cell_digest([outputs]) != bench.cell_digest([(block, block)])


def test_a_cell_that_cannot_be_calibrated_stays_nan_beside_a_computed_one(bench, monkeypatch):
    fixture = Path(__file__).resolve().parent / "fixture" / "palmer" / "0101"
    precip = np.load(fixture / "precips.npy").astype(np.float64)
    pet = np.load(fixture / "pet.npy").astype(np.float64)
    years = (1895, 1931, 1990)
    cells = np.stack([precip, precip + 1.0])
    real = palmer.scpdsi
    expected = real(precip, pet, bench.GRID_AWC_INCHES, *years)

    def fail_the_second_cell(p, *args):
        if p[0] == precip[0] + 1.0:
            raise ConvergenceError("no fit", algorithm="PDSI calibration")
        return real(p, *args)

    monkeypatch.setattr(palmer, "scpdsi", fail_the_second_cell)

    outputs = bench._scpdsi_cells(cells, np.stack([pet, pet]), years)

    np.testing.assert_array_equal(outputs[0][:, 0, 0], expected[0])  # same call, so bit for bit
    assert np.isnan(outputs[0][:, 1, 0]).all()


def test_a_start_up_row_has_no_throughput_or_client_memory(bench):
    summary = bench.summarize([{"wall_s": 1.0, "ru_maxrss_unit": "bytes"}] * 3, n_series=0, n_months=0)

    assert summary["series_per_s"] is None
    assert summary["peak_rss_bytes_max"] is None


def test_a_library_child_times_its_output_write(bench, monkeypatch, tmp_path):
    outputs = tuple(np.zeros(1536) for _ in range(4))
    monkeypatch.setattr(bench, "_timed_palmer", lambda *args: ([outputs], {"wall_s": 1.0}))
    out = tmp_path / "out.npy"

    sample = bench.child_library(
        {"workload": "series", "index": "pdsi", "mode": "loop", "backend": "python", "out": str(out)}
    )

    assert sample["write_s"] >= 0
    assert out.exists()


def test_octave_timing_script_times_every_call_of_the_committed_driver(bench):
    driver = (bench.RECIPES / "palmer-jonking93/jk_run_all.m").read_text()

    script = bench.jonking_timing_script(driver)

    # once in the one-division warm-up and once in the timed loop
    assert script.count("tw = tic; s = soilMoisture(") == 6
    assert script.count("tr = tic; [x, xm] = zPDSI(") == 2
    assert script.count("for k = 1:1\n") == 1
    for name in ("X", "Xm", "Z"):
        assert f"/work/out/supplied_pe_{name}.txt" in script


def test_octave_timing_script_refuses_a_changed_driver(bench):
    driver = (bench.RECIPES / "palmer-jonking93/jk_run_all.m").read_text()

    changed = driver.replace("[x, xm] = zPDSI(", "[a, b] = zPDSI(")

    with pytest.raises(SystemExit, match="changed"):
        bench.jonking_timing_script(changed)


def _write_recipes(bench, root, divisions):
    for name, folder, listing in (
        ("pdi_f-supplied-dp", "run", "run"),
        ("jonking93", "out", "data"),
        ("ktripa", "out", "out"),
        ("sibada", "out", "data"),
    ):
        for part in (folder, listing):
            (root / name / part).mkdir(parents=True, exist_ok=True)
        (root / name / folder / "provenance.json").write_text(json.dumps({"mode": "supplied-dp"}))
        (root / name / listing / "divisions.json").write_text(json.dumps({"divisions": divisions}))


def test_recipe_runs_are_accepted_only_on_all_the_fixture_divisions(bench, tmp_path):
    divisions = json.loads((bench.ROOT / "tests/fixture/nclimdiv/divisions.json").read_text())
    _write_recipes(bench, tmp_path / "all", divisions)
    _write_recipes(bench, tmp_path / "some", divisions[:3])

    assert set(bench.recipe_records(tmp_path / "all")) == {"pdi_f-supplied-dp", "jonking93", "ktripa", "sibada"}
    with pytest.raises(SystemExit, match="PALMER_DIVISIONS"):
        bench.recipe_records(tmp_path / "some")


def test_a_relative_argument_that_leaves_the_working_directory_is_refused(bench, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit, match="outside the working directory"):
        bench.main(["report", "../elsewhere.json"])


def test_samples_completed_before_a_failure_stay_in_the_checkpoint(bench, tmp_path):
    done = iter([(_sample(1.0), True), (_sample(2.0), True)])

    def job():
        if (result := next(done, None)) is None:
            raise SystemExit("child failed")
        return result

    checkpoint, out = tmp_path / "checkpoint.json", tmp_path / "out.json"
    jobs = [({"name": "x"}, job, 1, 12)]

    with pytest.raises(SystemExit, match="child failed"):
        bench.run_and_publish({}, jobs, 3, checkpoint, out)

    kept = json.loads(checkpoint.read_text())
    assert kept["complete"] is False
    assert [sample["wall_s"] for sample in kept["rows"][0]["samples"]] == [1.0, 2.0]
    assert not out.exists()


def test_the_report_keeps_each_row_s_timing_scope_and_emulation(bench, tmp_path):
    sample = {**_sample(1.0), "stages": "wall clock includes text output", "emulation": "linux/amd64 image"}
    row = bench.finish_row({"implementation": "x"}, [sample] * 3, [True] * 3, n_series=1, n_months=12)
    results = tmp_path / "palmer_performance_x.json"
    results.write_text(json.dumps({"rows": [row]}))

    header, _, line = bench.report([results]).splitlines()

    assert line.endswith("| wall clock includes text output; linux/amd64 image |")
    assert line.count("|") == header.count("|")


def test_a_row_with_nothing_to_compare_is_recorded_as_unchecked(bench):
    row = bench.finish_row({"name": "x"}, [_sample(1.0)] * 3, [None] * 3, n_series=0, n_months=0)

    assert row["equivalence_passed"] is None
    assert row["summary"]["median_s"] == 1.0


def test_a_work_directory_in_use_is_refused(bench, tmp_path):
    pytest.importorskip("fcntl")

    with bench.locked(tmp_path):
        second = bench.locked(tmp_path)
        with pytest.raises(SystemExit, match="in use"):
            second.__enter__()


def test_a_result_file_is_never_overwritten(bench, tmp_path):
    out = tmp_path / "out.json"
    out.write_text("kept")

    with pytest.raises(FileExistsError):
        bench.write_json(out, {}, replace=False)

    assert out.read_text() == "kept"
    assert list(tmp_path.iterdir()) == [out]


def test_a_full_grid_row_records_the_references_it_is_compared_with(bench, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "spawn", lambda spec: {"digest": f"{spec['backend']}-{spec['index']}"})

    rows = [row for row, *_ in bench.grid_jobs(tmp_path, months=12, cells=64, workloads=("pdsi", "scpdsi"))]

    recorded = {(row["index"], row["backend"]): row["reference_sha256"] for row in rows}
    assert recorded["pdsi", "rust"] == {"python": "python-pdsi", "rust": "rust-pdsi"}
    assert recorded["scpdsi", "rust"] == {"rust": "rust-scpdsi"}  # no python reference at this scale


def test_only_the_recipe_s_pinned_container_image_is_run(bench):
    script = (bench.RECIPES / "palmer-jonking93/run.sh").read_text()
    pinned = script.split("\nIMAGE=")[1].split("\n")[0]
    foreign = {"extra": {"image": "example.invalid/other@sha256:00"}}

    assert bench.pinned_image({"extra": {"image": pinned}}) == pinned
    with pytest.raises(SystemExit, match="not the recipe's"):
        bench.pinned_image(foreign)
