"""Offline checks for the measurement rules of the Palmer performance benchmark (REFIMPL-35)."""

import importlib.util
import json
import sys
from contextlib import nullcontext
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


def test_a_pooled_grid_sample_counts_failed_cells_across_blocks(bench, tmp_path, monkeypatch):
    inputs = np.zeros((3, 2, 1))
    for name in ("precip", "pet"):
        np.save(tmp_path / f"{name}_in.npy", inputs)
    good, failed = np.zeros((3, 1, 1)), np.full((3, 1, 1), np.nan)
    monkeypatch.setattr(bench, "_timed_pool", lambda *_: ([(good,) * 4, (failed,) * 4], _sample(1.0)))

    sample = bench.child_grid({"workload": "grid", "work": str(tmp_path), "index": "scpdsi", "mode": "pool"})

    assert sample["failed_cells"] == 1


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

    # once in the one-division warm-up and once in the timed loop; one of the four calls is in the JK_ONE_RUN branch
    assert script.count("tw = tic; s = soilMoisture(") == 8
    assert script.count("tr = tic; [x, xm] = zPDSI(") == 2
    assert script.count("for k = 1:1\n") == 1
    assert script.index("t_load = tic;") < script.index("Pin  = load(") < script.index("load_s = toc(t_load);")
    assert script.index("wall = toc(t0);") < script.index("t_write = tic;") < script.index("save('-ascii'")
    assert script.rindex("save('-ascii'") < script.index("write_s = toc(t_write);")
    assert "mod(k, 50)" not in script
    for name in ("X", "Xm", "Z"):
        assert f"/work/out/supplied_pe_{name}.txt" in script


@pytest.mark.parametrize("piece", ["[x, xm] = zPDSI(", "% -double writes 16 digits"])
def test_octave_timing_script_refuses_a_changed_driver(bench, piece):
    driver = (bench.RECIPES / "palmer-jonking93/jk_run_all.m").read_text()

    changed = driver.replace(piece, "removed")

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


def test_recipe_runs_are_accepted_only_on_all_the_fixture_divisions(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "verify_recipe_artifacts", lambda *_: None)
    divisions = json.loads((bench.ROOT / "tests/fixture/nclimdiv/divisions.json").read_text())
    _write_recipes(bench, tmp_path / "all", divisions)
    _write_recipes(bench, tmp_path / "some", divisions[:3])

    assert set(bench.recipe_records(tmp_path / "all")) == {"pdi_f-supplied-dp", "jonking93", "ktripa", "sibada"}
    with pytest.raises(SystemExit, match="PALMER_DIVISIONS"):
        bench.recipe_records(tmp_path / "some")


def test_recipe_artifact_verification_refuses_a_changed_binary_or_checkout(bench, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(bench.RECIPES))
    from _provenance import artifact_sha256

    pdi = tmp_path / "pdi_f-supplied-dp/run/pdi"
    pdi.parent.mkdir(parents=True)
    pdi.write_bytes(b"original")
    records = {"pdi_f-supplied-dp": {"pdi_executable_sha256": artifact_sha256(pdi)}}
    for name in ("jonking93", "ktripa", "sibada"):
        records[name] = {"upstream_commit": bench._recipe_pin(name, "UPSTREAM_SHA")}
    for package, field in (("scPDSI", "scpdsi_artifact_sha256"), ("Rcpp", "rcpp_artifact_sha256")):
        directory = tmp_path / "sibada/rlib" / package
        directory.mkdir(parents=True)
        (directory / "DESCRIPTION").write_text(package)
        records["sibada"][field] = artifact_sha256(directory)
    modified = False

    def git_output(*command):
        name = Path(command[2]).parent.name
        if command[3] == "rev-parse":
            return records[name]["upstream_commit"]
        return " M scpdsi_tools.py" if modified and name == "ktripa" else ""

    monkeypatch.setattr(bench, "_output", git_output)
    bench.verify_recipe_artifacts(tmp_path, records)
    modified = True
    with pytest.raises(SystemExit, match="clean pinned revision"):
        bench.verify_recipe_artifacts(tmp_path, records)
    modified = False
    pdi.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="fingerprint missing or changed"):
        bench.verify_recipe_artifacts(tmp_path, records)


def test_cached_grid_uses_only_the_verified_window_and_dimension_order(bench, tmp_path, monkeypatch):
    import xarray as xr

    monkeypatch.syspath_prepend(str(bench.ROOT / "intercomparison"))
    import t4_nclimgrid

    from climate_indices.drought import eto

    tier = tmp_path / "tier.nc"
    xr.Dataset(
        {
            "prcp": (("lat", "lon", "time"), [[[0.0, 25.4, 50.8]]], {"units": "millimeter"}),
            "tavg": (("time", "lat", "lon"), [[[0.0]], [[11.0]], [[12.0]]], {"units": "degree_Celsius"}),
        },
        coords={
            "time": np.array(["1980-12", "1981-01", "1981-02"], dtype="datetime64[ns]"),
            "lat": [40],
            "lon": [-100],
        },
    ).to_netcdf(tier)
    expected = t4_nclimgrid.tier_summary(tier, tier)["content_sha256"]
    provenance = tmp_path / "tier-provenance.json"
    provenance.write_text(json.dumps({"checksum_sha256": expected}))
    monkeypatch.setattr(t4_nclimgrid, "PROVENANCE_PATH", provenance)
    monkeypatch.setattr(bench, "SUBSET_CELLS", 1)
    monkeypatch.setattr(bench, "_backend", lambda _: nullcontext())
    monkeypatch.setattr(eto, "eto_thornthwaite", lambda temperature, *_, **__: temperature)
    work = tmp_path / "scratch"
    work.mkdir()

    record = bench.prepare_grid(tmp_path, work, tier, tier)

    assert record["months"] == 2
    assert record["land_cells"] == 1
    np.testing.assert_allclose(np.load(work / "precip_in.npy")[:, 0, 0], [1.0, 2.0])
    np.testing.assert_allclose(np.load(work / "pet_in.npy")[:, 0, 0], np.array([11.0, 12.0]) / 25.4)


def test_hardware_accepts_macos_without_core_levels(bench, monkeypatch):
    monkeypatch.setattr(bench.sys, "platform", "darwin")
    monkeypatch.setattr(bench, "_output", lambda *_: "unknown")

    assert bench.hardware()["core_levels"] == []


def test_benchmark_does_not_reuse_user_files_as_scratch(bench, tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    user_file = tmp_path / "timed.npy"
    user_file.write_bytes(b"keep me")
    scratch = []

    def library_jobs(work):
        scratch.append(work)
        (work / "timed.npy").write_bytes(b"temporary")
        return []

    monkeypatch.setattr(bench, "library_jobs", library_jobs)
    monkeypatch.setattr(bench, "hardware", dict)
    out = tmp_path / "results.json"

    assert bench.main(["library", "--work", str(tmp_path), "--out", str(out)]) == 0
    assert user_file.read_bytes() == b"keep me"
    assert not scratch[0].exists()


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
    with pytest.raises(SystemExit, match="incomplete benchmark checkpoint"):
        bench.report([checkpoint])


def test_the_report_keeps_each_row_s_timing_scope_and_emulation(bench, tmp_path):
    sample = {**_sample(1.0), "stages": "wall clock includes\ntext output | example", "emulation": "linux/amd64 image"}
    row = bench.finish_row({"implementation": "x"}, [sample] * 3, [True] * 3, n_series=1, n_months=12)
    results = tmp_path / "palmer_performance_x.json"
    results.write_text(json.dumps({"rows": [row]}))

    header, _, line = bench.report([results]).splitlines()

    assert line.endswith(r"| wall clock includes text output \| example; linux/amd64 image |")
    assert line.replace(r"\|", "").count("|") == header.count("|")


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


def test_a_full_grid_row_rejects_a_mismatching_digest(bench, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "spawn", lambda _: {"digest": "different"})
    base = {"workload": "grid", "index": "pdsi"}
    _, job = bench._grid_job(tmp_path, base, {"python": "reference"}, "python", ("block", 0, 0))

    assert job()[1] is False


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
    with pytest.raises(SystemExit, match="no image pin"):
        bench.pinned_image({})
    with pytest.raises(SystemExit, match="not the recipe's"):
        bench.pinned_image(foreign)
