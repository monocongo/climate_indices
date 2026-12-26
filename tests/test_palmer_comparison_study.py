"""Offline tests of the REFIMPL-31 study code (issue 1633): no comparator is downloaded or run."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from types import ModuleType

import numpy as np
import pytest

from climate_indices.drought._palmer_selfcal import DurationFactors, index_from_anomalies

ROOT = Path(__file__).parent.parent
PALMER_FIXTURES = ROOT / "tests/fixture/palmer"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


study = _load("refimpl31_study", ROOT / "intercomparison/studies/refimpl-31-palmer/study.py")
instrument = _load(
    "refimpl31_instrument", ROOT / "docs/research/reference-papers/containers/palmer-ncei-pdi/instrument.py"
)


@pytest.fixture(scope="module")
def stages_0101(palmer_division_inputs):
    precips, pet, awc = palmer_division_inputs["0101"]
    return {index: study.library_stages(precips, pet, awc, index) for index in ("pdsi", "scpdsi")}


@pytest.mark.parametrize(
    ("stage", "fixture"),
    [
        ("alpha", "alphas"),
        ("beta", "betas"),
        ("gamma", "gammas"),
        ("delta", "deltas"),
        ("z", "zindex"),
        ("pdsi", "pdsi"),
        ("phdi", "phdi"),
        ("pmdi", "pmdi"),
    ],
)
def test_library_stage_chain_reproduces_the_standard_fixtures(stages_0101, stage, fixture) -> None:
    expected = np.load(PALMER_FIXTURES / "0101" / f"{fixture}.npy")
    # the tolerance tests/test_palmer.py holds these arrays to
    np.testing.assert_allclose(stages_0101["pdsi"][stage], expected, rtol=0, atol=5e-5)


def test_stage_chain_is_the_one_behind_the_public_functions(stages_0101) -> None:
    for index, stages in stages_0101.items():
        # d and the unscaled Z are two views of one chain: Z = K * d
        np.testing.assert_allclose(
            stages["z"], np.tile(stages["k"], 128) * stages["d"], rtol=0, atol=1e-10, err_msg=index
        )
    # the public Z is this chain's Z, rescaled so that the 2nd and 98th percentiles of the first-pass index are -4 and 4
    scpdsi = stages_0101["scpdsi"]
    wetm, wetb, drym, dryb = scpdsi["dur"]
    factors = DurationFactors(
        p_dry=dryb / (drym + dryb), q_dry=1 / (drym + dryb), p_wet=wetb / (wetm + wetb), q_wet=1 / (wetm + wetb)
    )
    first_pass = index_from_anomalies(anomalies=scpdsi["z"], duration_factors=factors).x
    calibration = slice((study.CAL_FIRST - study.START_YEAR) * 12, (study.CAL_LAST - study.START_YEAR + 1) * 12)
    dry, wet = np.percentile(first_pass[calibration], [2, 98], method="hazen")
    rescaled = scpdsi["z"] * np.where(scpdsi["z"] < 0.0, -4.0 / dry, 4.0 / wet)
    np.testing.assert_allclose(scpdsi["z_final"], rescaled, rtol=1e-9, atol=0)
    np.testing.assert_array_equal(stages_0101["scpdsi"]["k"], stages_0101["scpdsi"]["kprime"])
    assert {"xrec_pdi", "xrec_wells"} <= stages_0101["pdsi"].keys()


def test_attribution_names_the_first_compared_stage_that_differs() -> None:
    classes = {"pr": "numerically identical", "alpha": "equivalent", "kprime": "above reporting precision",
               "z": "above reporting precision", "pdsi": "category-changing", "phdi": "below reporting precision"}  # fmt: skip
    assert study.attribute(classes) == {"first_differing_stage": "kprime", "final_above_reporting_precision": ["pdsi"]}
    assert study.attribute({"z": "equivalent"}) == {
        "first_differing_stage": None,
        "final_above_reporting_precision": [],
    }
    assert study.attribute({"pdsi": "no overlap"})["final_above_reporting_precision"] == []


def test_pair_comparison_makes_a_valid_metrics_document(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    divisions = ["0101", "0102"]
    z = np.linspace(-5, 5, 48).reshape(2, 24)
    a = {"z": z, "pdsi": z, "kprime": np.ones((2, 12))}
    b = {"z": z, "pdsi": z + np.array([[0.0], [0.6]]), "kprime": np.ones((2, 12)), "dur": np.zeros((2, 4))}
    records, attribution = study.compare_pair(a, b, divisions, implementations=["x", "y"], fields={"rung": "P1"})
    assert attribution["compared_stages"] == ["kprime", "z", "pdsi"]
    assert attribution["units"]["0101"]["first_differing_stage"] is None
    assert attribution["units"]["0102"]["first_differing_stage"] == "pdsi"
    assert attribution["units"]["0102"]["classes"]["pdsi"] == "category-changing"
    study.metrics.write_metrics(
        tmp_path / "metrics.json",
        {
            "schema_version": 1,
            "protocol_version": study.metrics.PROTOCOL_VERSION,
            "study": "refimpl-31-palmer",
            "created": "2026-11-30",
            "harness": {"git_commit": "0" * 40, "git_dirty": False},
            "preregistration": None,
            "manifest_sha256": "0" * 64,
            "records": records,
        },
    )


def test_pdsi_class_edges_follow_the_upper_inclusive_rule() -> None:
    codes = study.metrics.classify([-4.0, -1.0, -0.5, 0.5, 0.51], study.PDSI_EDGES)
    assert codes.tolist() == [0, 3, 4, 5, 6]


def test_every_pair_names_registered_runs() -> None:
    assert {run for pair in study.PAIRS for run in pair} <= study.RUNS.keys()


def test_absent_run_is_none_and_a_run_lacking_a_division_stops(tmp_path: Path) -> None:
    assert study.load_run("ktripa", tmp_path, ["0101"]) is None
    out = tmp_path / "ktripa/out"
    out.mkdir(parents=True)
    (out / "divisions.json").write_text('{"divisions": ["0102"]}')
    np.savez(out / "stages.npz", z=np.zeros((1, 1536)))
    assert study.load_run("ktripa", tmp_path, ["0101"]) is None  # no provenance.json: an unfinished run
    (out / "provenance.json").write_text("{}")
    with pytest.raises(SystemExit, match="has no divisions"):
        study.load_run("ktripa", tmp_path, ["0101"])


def test_run_rows_follow_the_requested_division_order(tmp_path: Path) -> None:
    out = tmp_path / "ktripa/out"
    out.mkdir(parents=True)
    (out / "divisions.json").write_text('{"divisions": ["0101", "0102"]}')
    (out / "provenance.json").write_text("{}")
    np.savez(out / "stages.npz", z=np.array([[1.0], [2.0]]))
    assert study.load_run("ktripa", tmp_path, ["0102", "0101"])["z"].tolist() == [[2.0], [1.0]]
    np.savez(out / "stages.npz", z=np.array([[1.0]]))  # left over from a run of fewer divisions
    with pytest.raises(SystemExit, match="one row per division"):
        study.load_run("ktripa", tmp_path, ["0101"])


def test_instrumented_pdi_f_fields_are_read_back(tmp_path: Path) -> None:
    def record(prefix: str, values) -> str:
        return prefix + "".join(f"{v:20.12f}" for v in values)

    months = np.arange(12.0)
    for unit in (21, 22, 23, 24, 32, 33, 34, 35, 36, 37, 38, 39):
        lines = [record(f"0101 {1895 + year:4d}", months + unit) for year in range(128)]
        if unit == 22:
            lines[-1] = record("0101 2022", [-99.99] * 12)
        (tmp_path / f"fort.{unit}").write_text("\n".join(lines) + "\n")
    # unit 20: ALP BET GAM DEL AK, nine means, AKHAT, DBAR, TRAT
    coefficients = [record(f"0101{m:3d}", np.arange(17.0) + 1) for m in range(1, 13)]
    (tmp_path / "fort.20").write_text("\n".join(coefficients) + "\n")

    stages = study.load_pdi_f_supplied(tmp_path, ["0101"])

    assert stages["z"].shape == (1, 1536)
    assert stages["z"][0, :2].tolist() == [23.0, 24.0]
    assert np.isnan(stages["pdsi"][0, -12:]).all()
    assert np.isfinite(stages["pdsi"][0, :-12]).all()
    assert [stages[s][0, 0] for s in ("alpha", "delta", "k", "kprime", "trat")] == [1.0, 4.0, 5.0, 15.0, 17.0]
    assert stages["d"][0, 0] == pytest.approx(23.0 / 5.0)


def test_instrument_requires_each_anchor_exactly_once() -> None:
    source = "\n".join(old for old, _ in instrument.SUBSTITUTIONS)
    assert instrument.instrument(source) == "\n".join(new for _, new in instrument.SUBSTITUTIONS)
    with pytest.raises(SystemExit, match="matches 0 times"):
        instrument.instrument("nothing")
    with pytest.raises(SystemExit, match="matches 2 times"):
        instrument.instrument(source + "\n" + source)


def test_recursion_crosscheck_counts_disagreeing_months() -> None:
    library = {"xrec_pdi": np.array([[0.0, 1.0, np.nan, 2.0]]), "xrec_wells": np.array([[0.0, 3.0, 1.0, 2.0 + 1e-12]])}
    assert study.recursion_crosscheck(library) == {"months": 3, "disagreeing": 1, "share": 1 / 3, "max_abs": 2.0}


def test_published_pdi_f_columns_are_read_back(tmp_path: Path) -> None:
    for unit in (21, 22, 23, 24):
        lines = [f"0101 {1895 + year:4d}" + "".join(f"{unit + m / 100:7.2f}" for m in range(12)) for year in range(128)]
        lines[0] = "0101 1895" + " -99.99" * 12
        (tmp_path / f"fort.{unit}").write_text("\n".join(lines) + "\n")
    stages = study.load_pdi_f_published(tmp_path, ["0101"])
    assert np.isnan(stages["z"][0, :12]).all()
    assert [stages[s][0, 13] for s in ("pmdi", "pdsi", "z", "phdi")] == [21.01, 22.01, 23.01, 24.01]


def test_jonking93_matrices_map_to_their_stages(tmp_path: Path) -> None:
    files = ("X", "Xm", "Z", "pr", "pro", "ploss", "D", "alpha", "beta", "gamma", "delta", "Kprime", "K", "trat")
    for number, name in enumerate(files):
        np.savetxt(tmp_path / f"supplied_pe_{name}.txt", np.full((1, 12), float(number)))  # one division: one row
    stages = study.load_jonking93(tmp_path)
    assert all(values.shape == (1, 12) for values in stages.values())
    expected = {"pdsi": 0, "pmdi": 1, "z": 2, "pl": 5, "d": 6, "kprime": 11, "k": 12, "trat": 13}
    assert {stage: stages[stage][0, 0] for stage in expected} == expected


def test_a_tagged_comparison_needs_every_run_clean_and_from_one_commit() -> None:
    runs = {"jonking93": {}, "ktripa": None}
    provenance = {"jonking93": {"git_commit": "a", "git_dirty": True}}
    population = study.all_divisions()
    assert study.registration_problems(runs, provenance, "b", population) == [
        "run absent: ktripa",
        "jonking93: made at a, compared at b",
        "jonking93: made from a modified working tree",
    ]
    clean = {"jonking93": {"git_commit": "a", "git_dirty": False}}
    assert study.registration_problems({"jonking93": {}}, clean, "a", population[::-1]) == []
    for divisions in (["0101"], [*population, "0101"], [*population[1:], population[1]]):
        (problem,) = study.registration_problems({"jonking93": {}}, clean, "a", divisions)
        assert "exactly once" in problem


def test_a_repeated_division_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        study.main(["compare", "--work", str(tmp_path), "--divisions", "0101,0101"])
    assert "more than once" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["python", "native"])
def test_library_run_and_comparison_end_to_end(tmp_path: Path, backend: str) -> None:
    pytest.importorskip("jsonschema")
    if backend == "native":
        pytest.importorskip("climate_indices._native")
    previous = study.sys.modules["climate_indices.drought.palmer"]._native
    # the native run raises SystemExit if any Palmer kernel falls back to Python
    study.write_library(tmp_path, backend, ["0101"])
    assert study.sys.modules["climate_indices.drought.palmer"]._native is previous
    study.compare(tmp_path, ["0101"], None)
    manifest = study.contract.read_json(tmp_path / "results/inputs.json")
    assert manifest["runs"][f"library-{backend}"]["backend"] == backend
    assert "tests/fixture/palmer/0101/scdurfact.npy" in manifest["inputs"]
    document = study.metrics.read_metrics(tmp_path / "results/metrics.json")
    rows = {record["row"] for record in document["records"]}
    assert rows == ({4, 5, 6, 7, 8, 9, 16, 17} if backend == "python" else set())


def test_native_run_fails_when_a_kernel_is_never_reached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("climate_indices._native")
    monkeypatch.setattr(study, "NATIVE_KERNELS", (*study.NATIVE_KERNELS, "palmer_water_balance_v2"))
    from climate_indices import _native_backend

    monkeypatch.setattr(_native_backend, "kernels", lambda native, *names: native)
    with pytest.raises(SystemExit, match="fell back to Python"):
        study.write_library(tmp_path, "native", ["0101"])
    assert not (tmp_path / "library-native/provenance.json").exists()


def test_a_run_must_record_the_configuration_its_directory_names() -> None:
    matching = {"library-native": {"backend": "native"}, "pdi_f-supplied-dp": {"mode": "supplied-dp"}, "ktripa": {}}
    assert study.identity_problems(matching) == []
    assert study.identity_problems({"pdi_f-supplied-dp": {"mode": "supplied-sp"}, "library-native": {}}) == [
        "pdi_f-supplied-dp: recorded mode is 'supplied-sp', expected 'supplied-dp'",
        "library-native: recorded backend is None, expected 'native'",
    ]


def test_a_tagged_comparison_records_the_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jsonschema")
    study.write_library(tmp_path, "python", ["0101"])
    git = study._provenance._git

    def listing(repo: Path, *arguments: str) -> str:
        if arguments[0] == "for-each-ref":
            return f"prereg/1633-1 {'a' * 40} {'b' * 40} prereg/1633-1"
        return git(repo, *arguments)

    environment = study._provenance.environment
    monkeypatch.setattr(study._provenance, "_git", listing)
    # the comparison under test must not depend on whether this checkout is modified
    monkeypatch.setattr(study._provenance, "environment", lambda repo: {**environment(repo), "git_dirty": False})
    monkeypatch.setattr(study, "registration_problems", lambda *arguments: [])
    study.compare(tmp_path, ["0101"], "prereg/1633-1")
    assert study.metrics.read_metrics(tmp_path / "results/metrics.json")["preregistration"] == {
        "tag": "prereg/1633-1",
        "commit": "b" * 40,
    }


def test_an_interrupted_comparison_leaves_no_earlier_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jsonschema")
    study.write_library(tmp_path, "python", ["0101"])
    study.compare(tmp_path, ["0101"], None)

    def interrupt(*arguments: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(study.contract, "write_json", interrupt)
    with pytest.raises(KeyboardInterrupt):
        study.compare(tmp_path, ["0101"], None)
    assert list((tmp_path / "results").iterdir()) == []


def test_only_a_study_tag_reaches_git() -> None:
    assert study.prereg_tag_argument("prereg/1633-12") == "prereg/1633-12"
    for value in ("--output=x", "main", "prereg/1633-1^{tree}", "prereg/1633-0", "prereg/1633-1\n"):
        with pytest.raises(study.argparse.ArgumentTypeError):
            study.prereg_tag_argument(value)


def _run_git(directory: Path, *arguments: str) -> str:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(["git", *arguments], cwd=directory, env=env, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def test_preregistration_reads_the_tag_object_types_of_a_real_repository(tmp_path: Path) -> None:
    _run_git(tmp_path, "init", "--quiet")
    _run_git(
        tmp_path,
        "-c",
        "user.name=study",
        "-c",
        "user.email=study@example.invalid",
        "commit",
        "--quiet",
        "--allow-empty",
        "-m",
        "one",
    )
    _run_git(
        tmp_path,
        "-c",
        "user.name=study",
        "-c",
        "user.email=study@example.invalid",
        "tag",
        "-a",
        "prereg/1633-1",
        "-m",
        "registered",
    )
    _run_git(tmp_path, "tag", "prereg/1633-2")
    # a lightweight ref on the annotated tag object: the listing shows that tag's name in %(tag)
    _run_git(tmp_path, "update-ref", "refs/tags/prereg/1633-4", _run_git(tmp_path, "rev-parse", "prereg/1633-1"))
    lookup = study._provenance.preregistration
    assert lookup(repo=tmp_path, tag="prereg/1633-1") == {
        "tag": "prereg/1633-1",
        "commit": _run_git(tmp_path, "rev-parse", "HEAD"),
    }
    for tag in ("prereg/1633-2", "prereg/1633-4"):
        with pytest.raises(SystemExit, match="lightweight tag; the protocol requires an annotated tag"):
            lookup(repo=tmp_path, tag=tag)
    with pytest.raises(SystemExit, match="no such tag"):
        lookup(repo=tmp_path, tag="prereg/1633-3")


def test_preregistration_looks_the_tag_up_without_passing_it_to_git(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def listing(repo: Path, *arguments: str) -> str:
        calls.append(arguments)
        return "prereg/1633-1 aaa bbb prereg/1633-1\nprereg/1633-2 ccc  \nprereg/1633-4 aaa bbb prereg/1633-1"

    monkeypatch.setattr(study._provenance, "_git", listing)
    lookup = study._provenance.preregistration
    assert lookup(repo=study.ROOT, tag="prereg/1633-1") == {"tag": "prereg/1633-1", "commit": "bbb"}  # annotated
    with pytest.raises(SystemExit, match="lightweight tag; the protocol requires an annotated tag"):
        lookup(repo=study.ROOT, tag="prereg/1633-2")  # lightweight
    with pytest.raises(SystemExit, match="lightweight tag; the protocol requires an annotated tag"):
        lookup(repo=study.ROOT, tag="prereg/1633-4")  # lightweight, pointing at another tag's object
    with pytest.raises(SystemExit, match="no such tag"):
        lookup(repo=study.ROOT, tag="prereg/1633-3")
    assert all("prereg/1633" not in argument for call in calls for argument in call)


def test_provenance_keeps_measured_fields_and_one_commit(tmp_path: Path) -> None:
    head = study._provenance.snapshot(study.ROOT).partition("+")[0]
    for started_at, extra, message in ((head, {"git_dirty": "False"}, "cannot be supplied"), ("0" * 40, {}, "moved")):
        with pytest.raises(SystemExit, match=message):
            study._provenance.write(study.ROOT, tmp_path, started_at, **extra)
        assert list(tmp_path.iterdir()) == []
    study._provenance.write(study.ROOT, tmp_path, head, mode="published")
    assert [path.name for path in tmp_path.iterdir()] == ["provenance.json"]
    assert study.contract.read_json(tmp_path / "provenance.json")["mode"] == "published"
    # a tree that was modified at the start stays dirty, however it looks at the end
    study._provenance.write(study.ROOT, tmp_path, f"{head}+dirty")
    assert study.contract.read_json(tmp_path / "provenance.json")["git_dirty"] is True


def test_a_checkout_that_changes_during_a_comparison_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = iter(["a", "a", "a+dirty"])  # at the start, in environment(), after the inputs are read
    monkeypatch.setattr(study._provenance, "snapshot", lambda repo: next(snapshots))
    with pytest.raises(SystemExit, match="changed during the comparison"):
        study.compare(tmp_path, ["0101"], None)
    assert not (tmp_path / "results").exists()


# --- verdicts (issue 1633, Amendment 3): the registered criteria applied to a comparison's files ---

verdicts = _load("refimpl31_verdicts", ROOT / "intercomparison/studies/refimpl-31-palmer/verdicts.py")
_H3 = {"months": 528384, "disagreeing": 33373, "share": 33373 / 528384, "max_abs": 8.135}


def _results(
    tmp_path: Path,
    *,
    unit: dict[tuple[str, str, str], dict] | None = None,
    mismatch: dict[tuple[str, str, str], float | None] | None = None,
    drop: tuple[str, str, str] | None = None,
    drop_mismatch: tuple[str, str, str] | None = None,
    omit: tuple[str, str] | None = None,
    only: tuple[str, str] | None = None,
    extra_division: str | None = None,
    duplicate: dict | None = None,
    no_h3: bool = False,
    crosscheck: dict | None = None,
    **changes: object,
) -> Path:
    """Every registered pair, stage and division equivalent, except the keys given as (pair label, stage, division)."""
    unit, mismatch = unit or {}, mismatch or {}
    records = []
    for pair, stage in {(p, s) for rows in verdicts.HYPOTHESES.values() for p, s, _ in rows}:
        label = " vs ".join(pair)
        if omit == (label, stage) or (only and only != (label, stage)):
            continue
        for division in (*study.all_divisions(), *([extra_division] if extra_division else [])):
            key = (label, stage, division)
            if key == drop:
                continue
            options = {"stage": stage, "pair": label}
            common = {"implementations": ["x", "y"], "unit": division, "options": options}
            records.append({"row": 5, **common, "values": unit.get(key, {"class": "equivalent", "d": 1e-9})})
            if key != drop_mismatch:
                records.append({"row": 9, **common, "values": {"value": mismatch.get(key, 0.0)}})
    records += [duplicate] if duplicate else []
    _write_metrics(tmp_path, records, **changes)
    attribution = {} if no_h3 else {"H3 recursion cross-check": crosscheck or _H3}
    (tmp_path / "attribution.json").write_text(json.dumps(attribution))
    return tmp_path


def _write_metrics(tmp_path: Path, records: list[dict], **changes: object) -> Path:
    """metrics.json of the registered comparison, beside the inputs.json it records."""
    (tmp_path / "inputs.json").write_text("{}")
    document = {
        "preregistration": {"tag": "prereg/1633-1", "commit": verdicts.TAG_COMMIT},
        "harness": {"git_commit": "a" * 40, "git_dirty": False},
        "manifest_sha256": study.contract.sha256_file(tmp_path / "inputs.json"),
        "records": records,
        **changes,
    }
    (tmp_path / "metrics.json").write_text(json.dumps(document))
    return tmp_path


# The hypotheses table of docs/research/reference-papers/palmer-comparison-prereg.md at prereg/1633-1, written out by
# hand. _results() is built from verdicts.HYPOTHESES, so only a literal copy can catch a wrong cell in that table.
_PDI, _JON, _KTR, _WELLS = (
    "library-python/pdsi vs pdi_f-supplied-dp",
    "library-python/pdsi vs jonking93",
    "library-python/scpdsi vs ktripa",
    "library-python/scpdsi vs wells-oracle",
)
_BACKENDS = ("library-native/pdsi vs library-python/pdsi", "library-native/scpdsi vs library-python/scpdsi")
_REGISTERED: dict[str, set[tuple[str, str, str]]] = {
    "H1a": {(_PDI, "z", "class")},
    "H1b": {(b, "z", "class") for b in _BACKENDS},
    "H1c": {(_KTR, "z", "class")},
    "H1d": {(_WELLS, "z_final", "oracle")},
    "H2a": {(_PDI, i, "class") for i in ("pdsi", "phdi", "pmdi")},
    "H2b": {(_JON, i, "class") for i in ("pdsi", "pmdi")},
    "H2c": {(b, i, "class") for b in _BACKENDS for i in ("pdsi", "phdi", "pmdi")},
    "H2d": {(_WELLS, i, "oracle") for i in ("pdsi", "phdi", "pmdi")},
    "H4a": {(_KTR, i, "class") for i in ("kprime", "z")},
    "H4b": {(_WELLS, "dur", "oracle")},
}
_ROWS = [(name, *row) for name, rows in _REGISTERED.items() for row in sorted(rows)]


def test_the_hypotheses_table_is_the_registered_one() -> None:
    table = {n: {(" vs ".join(p), s, c) for p, s, c in rows} for n, rows in verdicts.HYPOTHESES.items()}
    assert table == _REGISTERED
    assert verdicts.EXPECTATIONS == {
        1: ("H1a", "H1b", "H1c", "H1d"),
        2: ("H2a", "H2b", "H2c", "H2d"),
        3: ("H3",),
        4: ("H4a", "H4b"),
    }


def test_the_tag_and_its_commit_are_the_registered_ones() -> None:
    assert (verdicts.TAG, verdicts.TAG_COMMIT) == ("prereg/1633-1", "7d09408abcdddbeb4ee7d423979d3ddaa3bf7a6d")
    assert (verdicts.ORACLE_D, verdicts.H3_SHARE, verdicts.H3_SHARE_TOL) == (5e-5, 6.316, 0.05)
    assert (verdicts.H3_MAX, verdicts.H3_MAX_TOL) == (8.135, 0.001)


def test_every_registered_pair_and_stage_is_one_the_study_compares() -> None:
    labels = {" vs ".join(pair) for pair in study.PAIRS}
    assert {pair for _, pair, _, _ in _ROWS} <= labels
    assert {stage for _, _, stage, _ in _ROWS} <= set(study.STAGES)


@pytest.mark.parametrize(
    ("measured", "passes_class", "passes_oracle"),
    [
        ({"class": "numerically identical", "d": 0.0}, True, True),
        ({"class": "equivalent", "d": 1e-9}, True, True),
        ({"class": "equivalent", "d": 5.1e-5}, True, False),  # the class criterion reads the class, the oracle d
        ({"class": "category-changing", "d": 5e-5}, False, True),
        ({"class": "above reporting precision", "d": 0.01}, False, False),
        ({"class": "category-preserving", "d": 0.01}, False, False),
        ({"class": "no overlap", "d": None}, False, False),
    ],
)
@pytest.mark.parametrize(("name", "pair", "stage", "criterion"), _ROWS)
def test_each_registered_row_applies_its_own_criterion(
    tmp_path: Path,
    name: str,
    pair: str,
    stage: str,
    criterion: str,
    measured: dict,
    passes_class: bool,
    passes_oracle: bool,
) -> None:
    results = _results(tmp_path, unit={(pair, stage, "0101"): measured}, only=(pair, stage))  # no other row is read
    row = next(
        r for r in verdicts.verdicts(results)["hypotheses"][name]["rows"] if (r["pair"], r["stage"]) == (pair, stage)
    )
    assert (row["criterion"], row["divisions_recorded"]) == (criterion, 344)
    assert row["passed"] is (passes_oracle if criterion == "oracle" else passes_class)


def test_every_registered_hypothesis_passes_when_all_divisions_agree(tmp_path: Path) -> None:
    result = verdicts.verdicts(_results(tmp_path))
    assert all(h["passed"] for h in result["hypotheses"].values())
    assert {n: e["passed"] for n, e in result["expectations"].items()} == {"1": True, "2": True, "3": True, "4": True}
    assert result["expectations"]["4"]["hypotheses"] == ["H4a", "H4b"]
    assert {len(h["rows"]) for name, h in result["hypotheses"].items() if name != "H3"} <= {1, 2, 3, 6}


def test_one_division_in_another_class_fails_its_row_and_nothing_else(tmp_path: Path) -> None:
    key = ("library-python/pdsi vs pdi_f-supplied-dp", "pdsi", "0101")
    result = verdicts.verdicts(_results(tmp_path, unit={key: {"class": "category-changing", "d": 0.6}}))
    h2a = result["hypotheses"]["H2a"]
    assert [row["passed"] for row in h2a["rows"]] == [False, True, True]
    assert (h2a["rows"][0]["divisions_passing"], h2a["rows"][0]["max_d"]) == (343, 0.6)
    assert [n for n, e in result["expectations"].items() if not e["passed"]] == ["2"]
    assert result["hypotheses"]["H1a"]["passed"]  # the same pair, a different stage


def test_a_month_present_on_one_side_only_fails_a_pair_that_is_otherwise_equivalent(tmp_path: Path) -> None:
    key = ("library-python/scpdsi vs ktripa", "kprime", "0101")
    result = verdicts.verdicts(_results(tmp_path, mismatch={key: 1 / 1536}))
    assert [n for n, h in result["hypotheses"].items() if not h["passed"]] == ["H4a"]
    assert result["hypotheses"]["H4a"]["rows"][0]["max_mask_mismatch"] == 1 / 1536


def test_a_missing_division_fails_even_though_every_recorded_one_agrees(tmp_path: Path) -> None:
    result = verdicts.verdicts(_results(tmp_path, drop=("library-python/scpdsi vs ktripa", "z", "0101")))
    row = result["hypotheses"]["H1c"]["rows"][0]
    assert (row["passed"], row["divisions_recorded"], row["divisions_passing"]) == (False, 343, 343)


@pytest.mark.parametrize(
    ("measured", "passes"),
    [
        ({"class": "category-changing", "d": 5e-5}, True),  # the oracle criterion reads d, not the class
        ({"class": "equivalent", "d": 5.1e-5}, False),
        ({"class": "no overlap", "d": None}, False),
    ],
)
def test_the_oracle_criterion_is_an_absolute_tolerance_that_a_missing_d_cannot_meet(
    tmp_path: Path, measured: dict, passes: bool
) -> None:
    key = ("library-python/scpdsi vs wells-oracle", "z_final", "0101")
    result = verdicts.verdicts(_results(tmp_path, unit={key: measured}))
    assert result["hypotheses"]["H1d"]["passed"] is passes


@pytest.mark.parametrize(
    ("share", "max_abs", "passes"),
    [
        (0.0636, 8.1359, True),
        (0.0638, 8.135, False),
        (0.0626, 8.135, False),
        (0.06316, 8.1361, False),
        (0.06316, 8.1339, False),  # below the registered maximum by more than 0.001
        (0.06316, 8.1341, True),
    ],
)
def test_h3_needs_the_rate_and_the_maximum_each_within_its_registered_distance(
    tmp_path: Path, share: float, max_abs: float, passes: bool
) -> None:
    crosscheck = {"months": 528384, "disagreeing": 1, "share": share, "max_abs": max_abs}
    assert verdicts.verdicts(_results(tmp_path, crosscheck=crosscheck))["hypotheses"]["H3"]["passed"] is passes


def test_h3_needs_months_to_compare() -> None:
    assert not verdicts.h3({"months": 0, "disagreeing": 0, "share": 0.06316, "max_abs": 8.135})["passed"]


@pytest.mark.parametrize(
    ("kwargs", "failing"),
    [
        ({"drop_mismatch": ("library-python/scpdsi vs ktripa", "z", "0101")}, ["H1c", "H4a"]),  # no mask measure
        ({"mismatch": {("library-python/scpdsi vs ktripa", "z", "0101"): None}}, ["H1c", "H4a"]),  # an unmeasured one
        ({"omit": ("library-python/pdsi vs jonking93", "pmdi")}, ["H2b"]),  # nothing recorded for the pair and stage
        (
            {"extra_division": "9999"},
            [f"H{n}{x}" for n, x in ("1a", "1b", "1c", "1d", "2a", "2b", "2c", "2d", "4a", "4b")],
        ),
    ],
)
def test_a_pair_that_was_not_measured_in_the_registered_divisions_fails(
    tmp_path: Path, kwargs: dict, failing: list[str]
) -> None:
    result = verdicts.verdicts(_results(tmp_path, **kwargs))
    assert sorted(n for n, h in result["hypotheses"].items() if not h["passed"]) == sorted(failing)


def test_two_records_for_one_division_are_refused_rather_than_the_later_one_used(tmp_path: Path) -> None:
    pair, stage = "library-python/scpdsi vs ktripa", "z"
    options = {"stage": stage, "pair": pair}
    late = {
        "row": 5,
        "unit": "0101",
        "implementations": ["x", "y"],
        "options": options,
        "values": {"class": "equivalent", "d": 0.0},
    }
    first_bad = {**late, "values": {"class": "category-changing", "d": 3.0}}
    results = _results(tmp_path, unit={(pair, stage, "0101"): first_bad["values"]}, duplicate=late)
    with pytest.raises(SystemExit, match="two row 5 records for library-python/scpdsi vs ktripa z 0101"):
        verdicts.verdicts(results)


def test_a_comparison_without_the_h3_cross_check_is_refused_with_a_message(tmp_path: Path) -> None:
    results = _results(tmp_path, no_h3=True)
    with pytest.raises(SystemExit, match="H3 recursion cross-check"):
        verdicts.verdicts(results)


@pytest.mark.parametrize(
    "changes",
    [
        {"preregistration": None},
        {"preregistration": {"tag": "prereg/1633-2", "commit": verdicts.TAG_COMMIT}},
        {"preregistration": {"tag": "prereg/1633-1", "commit": "b" * 40}},
        {"harness": {"git_commit": "a" * 40, "git_dirty": True}},
        {"manifest_sha256": "0" * 64},
    ],
)
def test_a_comparison_that_is_not_the_registered_one_gets_no_verdicts(tmp_path: Path, changes: dict) -> None:
    results = _results(tmp_path, **changes)
    with pytest.raises(SystemExit):
        verdicts.verdicts(results)


def test_gzipped_metrics_give_the_same_verdicts_and_main_writes_them(tmp_path: Path) -> None:
    results = _results(tmp_path)
    expected = verdicts.verdicts(results)
    (results / "metrics.json.gz").write_bytes(gzip.compress((results / "metrics.json").read_bytes()))
    (results / "metrics.json").unlink()
    assert verdicts.verdicts(results) == expected
    verdicts.main([str(results)])
    assert json.loads((results / "verdicts.json").read_text())["expectations"]["3"] == {
        "hypotheses": ["H3"],
        "passed": True,
    }


def test_attribution_summary_counts_the_divisions_with_a_final_difference_by_first_stage() -> None:
    units = {
        "0101": {"first_differing_stage": "kprime", "final_above_reporting_precision": ["pdsi", "pmdi"]},
        "0102": {"first_differing_stage": "kprime", "final_above_reporting_precision": ["pdsi"]},
        "0103": {"first_differing_stage": "z", "final_above_reporting_precision": []},
        "0104": {"first_differing_stage": None, "final_above_reporting_precision": ["phdi"]},
    }
    entry = {"compared_stages": ["kprime", "z", "pdsi"], "units": units}
    assert verdicts.attributions({"a vs b": entry, "H3 recursion cross-check": _H3}) == {
        "a vs b": {
            "compared_stages": ["kprime", "z", "pdsi"],
            "divisions_with_final_difference": 3,
            "unattributed": 1,
            "by_first_differing_stage": {"kprime": 2},
        }
    }


# --- exploratory analyses (issue 1633, Amendment 5, post hoc) ---

exploratory = _load("refimpl31_exploratory", ROOT / "intercomparison/studies/refimpl-31-palmer/exploratory.py")


def test_locate_counts_the_differing_months_their_episodes_and_the_last_months() -> None:
    a = np.zeros((2, 40))
    b = a.copy()
    b[0, 3:6] = 1.0  # one episode of 3 months, far from the end
    b[0, 10] = 1.0  # one of 1
    b[1, -2:] = 2.0  # one of 2, in the last 24 months
    b[0, 38] = 1.0  # one of 1, in the same month as division 1's: that month counts 2, not 1
    b[1, 20] = 1e-7  # below the tolerance: not a difference
    assert exploratory.locate(a, b) == {
        "months": 7,
        "divisions": 2,
        "max_abs": 2.0,
        "months_in_last_24": 3,
        "episodes": 4,
        "median_episode_months": 1.5,  # 3, 1, 1 and 2
        "median_months_from_first_difference_to_end": 19.5,  # division 0 from month 3 (37), division 1 from month 38 (2)
        # element 0 is the record's last month: month 39 -> 0; 38 -> 1 (in both divisions); 10 -> 29; 5, 4, 3 -> 34, 35, 36
        "months_by_month_from_end": [1, 2] + [0] * 27 + [1] + [0] * 4 + [1, 1, 1] + [0] * 3,
    }


def test_summary_gives_each_pair_and_index_its_medians_and_largest_difference(tmp_path: Path) -> None:
    options = {"pair": "a vs b", "stage": "pdsi"}
    records: list[dict] = []
    for unit, mae, d in (("0101", 0.01, 0.1), ("0102", 0.03, 0.5), ("0103", 0.02, 0.2)):
        common = {"unit": unit, "options": options}
        records += [
            {"row": 4, **common, "values": {"mae": mae}},
            {"row": 5, **common, "values": {"class": "x", "d": d}},
            {"row": 6, **common, "values": {"share": 0.1}},
        ]
    records.append({"row": 5, "unit": None, "options": options, "values": {"class": "x", "d": 99.0}})  # not a division
    records.append({"row": 5, "unit": "0101", "options": {"pair": "a vs b", "stage": "z"}, "values": {"d": 7.0}})
    records += [
        {"row": 7, "unit": "0101", "options": options, "values": {"same_class": 0.9, "within_one": 1.0}},
        {"row": 7, "unit": "0102", "options": options, "values": {"same_class": 0.7, "within_one": 0.8}},
    ]
    _write_metrics(tmp_path, records)
    (tmp_path / "attribution.json").write_text(json.dumps({"a vs b": {"class_counts": {"pdsi": {"x": 3}}}}))
    expected = {
        "a vs b": {
            "pdsi": {
                "median_mae": 0.02,
                "median_d": 0.2,
                "median_share": 0.1,
                "median_same_class": pytest.approx(0.8),
                "median_within_one": pytest.approx(0.9),
                "max_d": 0.5,
                "divisions": 3,
                "class_counts": {"x": 3},
            }
        }
    }
    assert exploratory.summary(tmp_path) == expected
    (tmp_path / "metrics.json.gz").write_bytes(gzip.compress((tmp_path / "metrics.json").read_bytes()))  # as stored
    (tmp_path / "metrics.json").unlink()
    assert exploratory.summary(tmp_path) == expected


def test_summary_refuses_a_metrics_file_that_is_not_the_registered_comparison(tmp_path: Path) -> None:
    _write_metrics(tmp_path, [], manifest_sha256="0" * 64)
    (tmp_path / "attribution.json").write_text("{}")
    with pytest.raises(SystemExit, match="not the manifest"):
        exploratory.summary(tmp_path)


def test_locate_refuses_arrays_that_do_not_have_the_same_months() -> None:
    a = np.zeros((1, 30))
    b = a.copy()
    b[0, 5] = np.nan  # np.abs(a - b) > tolerance is False there, so the month would count as agreeing
    with pytest.raises(ValueError, match="same months"):
        exploratory.locate(a, b)


def test_closer_to_product_gives_the_share_of_differing_months_within_005_of_it_for_each_array() -> None:
    product = np.zeros((1, 8))
    a = np.array([[0.0, 0.01, 0.2, 0.3, 0.04, 0.5, np.nan, 0.0]])  # the library
    b = np.array([[0.0, 1.0, 0.0, 0.31, 0.9, 0.5, 1.0, np.nan]])  # the registered run
    # months that differ by more than 1e-6 and are finite in all three: columns 1, 2, 3, 4 (0 and 5 agree)
    assert exploratory._closer_to_product(a, b, product) == {"months": 4, "a_within_0.05": 0.5, "b_within_0.05": 0.25}
    # a is within 0.05 of the product at columns 1 and 4, b only at column 2, neither at column 3


def test_main_writes_the_summary_and_asks_for_what_a_command_needs(tmp_path: Path) -> None:
    _write_metrics(tmp_path, [])
    (tmp_path / "attribution.json").write_text("{}")
    exploratory.main(["summary", str(tmp_path)])
    assert json.loads((tmp_path / "exploratory.json").read_text()) == {}
    for argv in (["summary"], ["pdi-per-process"]):
        with pytest.raises(SystemExit, match="2"):
            exploratory.main(argv)


def test_windows_input_paths_match_the_registered_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "ROOT", PureWindowsPath("C:/repo"))
    monkeypatch.setattr(study.contract, "sha256_file", lambda _: "0" * 64)
    paths = study.input_manifest(["0101"])["inputs"]
    assert "tests/fixture/palmer/0101/temps.npy" in paths
    assert "tests/fixture/palmer/0101/pet.npy" in paths


def test_the_input_check_ignores_temps_npy_but_not_the_other_inputs(tmp_path: Path) -> None:
    recorded = json.loads(exploratory.RECORDED.read_text())
    temps = next(path for path in recorded["inputs"] if path.endswith("/temps.npy"))
    other = next(path for path in recorded["inputs"] if path.endswith("/pet.npy"))
    for path in (temps, other):
        recorded["inputs"][path] = "0" * 64
    problems = exploratory.registered_problems(tmp_path / "work", {}, recorded["divisions"], recorded)
    assert not any(temps in problem for problem in problems)  # the supplied-PE pdi.f never reads temps.npy
    assert any(other in problem for problem in problems)


def test_the_per_process_rerun_refuses_a_work_directory_that_is_not_the_run_under_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = json.loads(exploratory.RECORDED.read_text())
    changed_input = next(iter(recorded["inputs"]))
    recorded["inputs"][changed_input] = "0" * 64
    results = tmp_path / "results"
    results.mkdir()
    (results / study.INPUT_MANIFEST).write_text(json.dumps(recorded))  # the committed manifest is not read
    monkeypatch.setattr(exploratory, "_one_process", lambda *_: pytest.fail("a process ran before the checks"))
    with pytest.raises(SystemExit) as refused:
        exploratory.pdi_per_process(tmp_path / "work", results)
    message = str(refused.value)
    assert f"input differs from the run under analysis: {changed_input}" in message
    assert "run absent: pdi_f-supplied-dp" in message
    assert [path.name for path in results.iterdir()] == [study.INPUT_MANIFEST]  # nothing was written either


def test_the_run_check_reports_a_manifest_without_the_double_precision_run(tmp_path: Path) -> None:
    """``study.py compare`` leaves an absent run out of the manifest, unless it was given the registered tag."""
    manifest = {**study.input_manifest(["0101"]), "runs": {}}
    problems = exploratory.registered_problems(tmp_path, {"pdi_f-supplied-dp": None}, ["0101"], manifest)
    assert problems == ["run absent: pdi_f-supplied-dp", "run not in the manifest: pdi_f-supplied-dp"]


def test_the_per_process_rerun_needs_the_manifest_of_its_own_results(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="run `study.py compare` first"):
        exploratory.pdi_per_process(tmp_path / "work", tmp_path / "results")


def test_the_run_check_reads_the_manifest_it_is_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rebuilt executable and a new commit pass when the run's own manifest records them."""
    run = tmp_path / "pdi_f-supplied-dp" / "run"
    run.mkdir(parents=True)
    (run / "pdi").write_bytes(b"a rebuilt executable")
    provenance = {
        "git_commit": "f" * 40,
        "pdi_executable_sha256": study.contract.sha256_file(run / "pdi"),
        "soilcnst_sha256": "0" * 64,
    }
    (run / study._provenance.FILENAME).write_text(json.dumps(provenance))
    monkeypatch.setattr(exploratory, "soil_problems", lambda *_: [])
    manifest = {**study.input_manifest(["0101"]), "runs": {"pdi_f-supplied-dp": provenance}}
    runs: dict[str, dict[str, np.ndarray] | None] = {"pdi_f-supplied-dp": {}}
    assert exploratory.registered_problems(tmp_path, runs, ["0101"], manifest) == []
    (run / "pdi").write_bytes(b"another executable")
    (problem,) = exploratory.registered_problems(tmp_path, runs, ["0101"], manifest)
    assert "is not the file the run under analysis recorded" in problem
