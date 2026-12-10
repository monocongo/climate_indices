"""The R `SPEI` comparator adapter (REFIMPL-13, issue 1615).

R lives in the adapter's container, which CI does not build. CI checks the position-to-argument mapping,
and the frozen outputs of the pinned adapter against the committed R fixtures of
`tests/fixture/spei_loglogistic/` (made by a separate script on another machine) and against independent
closed forms. The live reruns run only where Docker and the image already exist.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy import stats

from climate_indices import lmoments
from climate_indices.drought import eto
from tests import intercomparison_adapters as adapters

ROOT = Path(__file__).parent.parent
ADAPTER_DIR = ROOT / "intercomparison" / "adapters" / "r_spei"
FIXTURES = ADAPTER_DIR / "fixtures"
REFERENCE = ROOT / "tests" / "fixture" / "spei_loglogistic"
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

mapping = adapters.load_module("r_spei_adapter_mapping", ADAPTER_DIR / "mapping.py")
CASES = tuple(sorted(path.name for path in FIXTURES.iterdir() if path.is_dir()))

POSITIONS = {
    "scale": 3,
    "calibration_period": "1981/2010",
    "distribution": "gamma",
    "estimator": "ub_pwm",
}


# --- position-to-argument mapping ---


def test_mapping_has_a_row_for_every_method_axis() -> None:
    schema = json.loads((ROOT / "docs/research/reference-papers/method_spec.schema.json").read_text())
    assert set(schema["$defs"]["axis_id"]["enum"]) <= set(mapping.MAPPING)
    assert {row.status for row in mapping.MAPPING.values()} == {"argument", "fixed"}


def test_readme_table_matches_the_mapping() -> None:
    readme = (ADAPTER_DIR / "README.md").read_text(encoding="utf-8")
    table = readme.split("| Position | Status | SPEI argument | Note |")[1].split("\n\n")[0]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    assert {row[0].strip("`"): row[1:] for row in cells} == {axis: list(row) for axis, row in mapping.MAPPING.items()}


@pytest.mark.parametrize(
    ("distribution", "spei_name", "location", "zero"),
    [
        ("gamma", "Gamma", "fixed_0", "zeros_excluded_from_fit_p0_not_applied"),
        ("pearson3", "PearsonIII", "fitted", "zeros_excluded_from_fit_p0_not_applied"),
        ("log_logistic", "log-Logistic", "fitted", "none"),
    ],
)
def test_distribution_tokens_become_spei_names_and_effective_positions(
    distribution: str, spei_name: str, location: str, zero: str
) -> None:
    arguments, effective = mapping.standardized_call(
        "spi", {**POSITIONS, "distribution": distribution}, _months(360, 1981)
    )
    assert arguments == {
        "scale": "3",
        "distribution": spei_name,
        "fit": "ub-pwm",
        "ref_start": "1981",
        "ref_end": "2010",
    }
    assert (effective["location_offset"], effective["zero_handling"]) == (location, zero)
    assert effective["calibration_period"] == "1981/2010"


@pytest.mark.parametrize(("token", "fit"), [("ub_pwm", "ub-pwm"), ("pp_pwm", "pp-pwm")])
def test_estimator_tokens(token: str, fit: str) -> None:
    arguments, effective = mapping.standardized_call("spei", {**POSITIONS, "estimator": token}, _months(360, 1981))
    assert arguments["fit"] == fit
    assert effective["plotting_position"] == "not_applicable"


def test_maximum_likelihood_is_log_logistic_only() -> None:
    arguments, _ = mapping.standardized_call(
        "spei", {**POSITIONS, "distribution": "log_logistic", "estimator": "ml"}, _months(360, 1981)
    )
    assert arguments["fit"] == "max-lik"
    times = _months(360, 1981)
    with pytest.raises(contract.ContractError, match="log_logistic only"):
        mapping.standardized_call("spei", {**POSITIONS, "estimator": "ml"}, times)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"estimator": "thom_closed_form"}, "estimator"),
        ({"distribution": "fisk"}, "distribution"),
        ({"scale": 0}, "scale"),
        ({"scale": 3.0}, "scale"),
        ({"calibration_period": "2010/1981"}, "calibration_period"),
        ({"calibration_period": "whole_record"}, "calibration_period"),
    ],
)
def test_positions_spei_cannot_realize_are_rejected(change: dict[str, Any], match: str) -> None:
    times = _months(360, 1981)
    with pytest.raises(contract.ContractError, match=match):
        mapping.standardized_call("spi", {**POSITIONS, **change}, times)


@pytest.mark.parametrize("key", ["scale", "distribution", "estimator", "calibration_period"])
def test_a_missing_required_position_is_rejected(key: str) -> None:
    positions = {k: v for k, v in POSITIONS.items() if k != key}
    times = _months(360, 1981)
    with pytest.raises(contract.ContractError, match=key):
        mapping.standardized_call("spi", positions, times)


def _months(n: int, first_year: int = 2000) -> list[str]:
    return [f"{first_year + i // 12}-{i % 12 + 1:02d}" for i in range(n)]


@pytest.mark.parametrize(
    ("index", "units", "times", "match"),
    [
        ("spi", {"precip": "mm", "pet": "mm"}, _months(24), "takes the inputs"),
        ("spei", {"precip": "mm"}, _months(24), "takes the inputs"),
        ("spei", {"precip": "mm", "pet": "inch"}, _months(24), "same units"),
        ("spei", {"precip": None, "pet": None}, _months(24), "same units"),
        ("spei", {"precip": " ", "pet": " "}, _months(24), "same units"),
        ("spei", {"precip": 1, "pet": 1}, _months(24), "same units"),
        ("spi", {"precip": "mm"}, [*_months(5), "2000-07"], "consecutive"),
        ("eddi", {"precip": "mm"}, _months(24), "index must be one of"),
    ],
)
def test_bad_inputs_are_rejected(index: str, units: dict[str, Any], times: list[str], match: str) -> None:
    with pytest.raises(contract.ContractError, match=match):
        mapping.check_inputs(index, times, units)


def test_the_effective_calibration_period_is_the_span_the_data_hold() -> None:
    """SPEI fits the months of the period the data hold, so the effective method may not echo the request."""
    data = _months(360, 1981)  # 1981-01 to 2010-12
    assert mapping.standardized_call("spi", POSITIONS, data)[1]["calibration_period"] == "1981/2010"
    # a window reaching past either end is reported as the months it covers, so diff_method warns
    for times, applied in (
        (_months(360, 1982), "1982/2010"),
        (_months(348, 1981), "1981/2009"),
        (data[2:], "1981-03/2010-12"),
        (_months(354, 1981), "1981-01/2010-06"),
    ):
        assert mapping.standardized_call("spi", POSITIONS, times)[1]["calibration_period"] == applied
    late_times = _months(120, 2011)
    with pytest.raises(contract.ContractError, match="shares no month with the data"):
        mapping.standardized_call("spi", {**POSITIONS, "calibration_period": "1991/2000"}, late_times)


@pytest.mark.parametrize(
    ("positions", "match"),
    [
        ({"pet_method": "FAO_PM98", "latitude": 35.0}, "pet_method"),
        ({"latitude": 35.0}, "pet_method"),
        ({"pet_method": "TW48"}, "latitude"),
        ({"pet_method": "TW48", "latitude": 91.0}, "latitude"),
        ({"pet_method": "TW48", "latitude": math.nan}, "latitude"),
        ({"pet_method": "TW48", "latitude": "35"}, "latitude"),
    ],
)
def test_pet_positions_spei_cannot_realize_are_rejected(positions: dict[str, Any], match: str) -> None:
    with pytest.raises(contract.ContractError, match=match):
        mapping.pet_call(positions)


@pytest.mark.parametrize(
    ("method", "units", "match"),
    [
        ("TW48", {"tasmin": "degC", "tasmax": "degC"}, "takes the inputs"),
        ("HG85", {"tasmin": "degC", "tasmax": "degC", "pr": "mm"}, "takes the inputs"),
        ("TW48", {"tas": "K"}, "must declare units"),
        ("DA02", {"tasmin": "degC", "tasmax": "degC", "pr": "inch"}, "must declare units"),
    ],
)
def test_bad_pet_inputs_are_rejected(method: str, units: dict[str, str], match: str) -> None:
    times = _months(24)
    with pytest.raises(contract.ContractError, match=match):
        mapping.check_inputs("pet", times, units, method)


def test_dockerfile_verifies_the_locked_spei_tarball() -> None:
    lock = (ROOT / "docs/research/reference-papers/comparators.lock.yaml").read_text(encoding="utf-8")
    digest = lock.split("SPEI_1.8.1.tar.gz")[1].split("sha256:")[1].split()[0]
    dockerfile = (ADAPTER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert f"{digest}  /tmp/SPEI_1.8.1.tar.gz" in dockerfile
    # the fits below were frozen with these versions, so a rebuild asserts them rather than recording a drift
    for package, version in (("SPEI", "1.8.1"), ("lmom", "3.3"), ("TLMoments", "0.7.5.3"), ("lmomco", "2.5.8")):
        assert f'v[["{package}"]] == "{version}"' in dockerfile


# --- adapter.py without R ---


def _adapter() -> ModuleType:
    return adapters.load_module("r_spei_adapter", ADAPTER_DIR / "adapter.py")


def _fake_docker(adapter: ModuleType, rows: list[str], inspect_status: int = 0, run_status: int = 0) -> Any:
    """Stand in for `docker`: answer the image inspection, and write what compute.R would into the mount."""

    def docker(*args: str, timeout: float = 0) -> subprocess.CompletedProcess[str]:
        if args[0] == "image":
            return subprocess.CompletedProcess(args, inspect_status, "sha256:abc linux/arm64\n", "no such image")
        assert "sha256:abc" in args  # the inspected image, not the tag
        assert adapter.IMAGE not in args
        assert args.index("timeout") < args.index("Rscript")
        assert timeout > adapter.R_SECONDS  # the container gives up before the client does
        assert args[args.index("--cap-drop") + 1] == "ALL"
        assert args[args.index("--security-opt") + 1] == "no-new-privileges"
        work = Path(next(a for a in args if a.endswith(":/work")).removesuffix(":/work"))
        docker.inputs = {path.stem: contract.read_series(path)[1] for path in work.glob("*.csv")}
        (work / "out" / "series.csv").write_text("\n".join(["time,value", *rows]) + "\n", encoding="utf-8")
        names = ("R", "SPEI", "lmom", "TLMoments", "lmomco")
        versions = "".join(f"{name}\t9.{i}\n" for i, name in enumerate(names))
        (work / "out" / "versions.tsv").write_text("name\tversion\n" + versions, encoding="utf-8")
        (work / "out" / "warnings.txt").write_text("a warning\n", encoding="utf-8")
        return subprocess.CompletedProcess(args, run_status, "", "boom" if run_status else "")

    return docker


def _spei_request() -> tuple[dict[str, Any], dict[str, tuple[list[str], list[float]]]]:
    times = _months(3, 1981)
    request = {"index": "spei", "positions": POSITIONS, "inputs": {"precip": {"units": "mm"}, "pet": {"units": "mm"}}}
    return request, {"precip": (times, [10.0, 20.0, 30.0]), "pet": (times, [1.0, 25.0, 4.5])}


def test_compute_passes_the_water_balance_and_reads_back_what_r_wrote(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter()
    docker = _fake_docker(adapter, ["1981-01,NA", "1981-02,-Inf", "1981-03,-0.5"])
    monkeypatch.setattr(adapter, "_docker", docker)
    result = adapter.compute(*_spei_request())
    assert docker.inputs == {"input": [9.0, -5.0, 25.5]}
    np.testing.assert_array_equal(result["series"]["spei"][1], [math.nan, -math.inf, -0.5])
    assert result["version"] == "9.1"
    assert result["software"]["container_platform"] == "linux/arm64"
    assert result["warnings"][-1] == "R: a warning"


@pytest.mark.parametrize(
    ("rows", "status", "match"),
    [(["1981-02,0", "1981-03,0", "1981-04,0"], 0, "another time axis"), ([], 1, "is not available")],
)
def test_compute_rejects_a_shifted_series_and_a_missing_image(
    monkeypatch: pytest.MonkeyPatch, rows: list[str], status: int, match: str
) -> None:
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_docker", _fake_docker(adapter, rows, status))
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match=match):
        adapter.compute(*spei_request)


def test_an_r_failure_and_a_malformed_series_are_contract_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_docker", _fake_docker(adapter, [], run_status=2))
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match="Rscript failed"):
        adapter.compute(*spei_request)
    for rows in (
        ["1981-01", "1981-02,1", "1981-03,2"],
        ["1981-01,0", "1981-02,0,0", "1981-03,0"],
        ["1981-01,0", "1981-02,x", "1981-03,0"],
    ):
        monkeypatch.setattr(adapter, "_docker", _fake_docker(adapter, rows))
        spei_request = _spei_request()
        with pytest.raises(contract.ContractError, match="malformed series|not a number"):
            adapter.compute(*spei_request)


def test_missing_docker_and_a_colon_in_a_mount_path_are_contract_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter()

    def absent(command: list[str], **kwargs: Any) -> None:
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(adapter.subprocess, "run", absent)
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match="docker is not installed"):
        adapter.compute(*spei_request)
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_docker", _fake_docker(adapter, []))
    monkeypatch.setattr(adapter, "COMPUTE_R", ADAPTER_DIR / "a:b" / "compute.R")
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match="contains ':'"):
        adapter.compute(*spei_request)


def test_compute_rejects_inputs_on_different_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_docker", _fake_docker(adapter, []))
    request, inputs = _spei_request()
    inputs["pet"] = (_months(3, 1982), inputs["pet"][1])
    with pytest.raises(contract.ContractError, match="share one time axis"):
        adapter.compute(request, inputs)


def test_a_symlinked_container_output_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whoever ran the container can put a link in the mount; what it wrote must be a regular file."""
    adapter = _adapter()

    def docker(*args: str, timeout: float = 0) -> subprocess.CompletedProcess[str]:
        if args[0] == "image":
            return subprocess.CompletedProcess(args, 0, "sha256:abc linux/arm64\n", "")
        work = Path(next(a for a in args if a.endswith(":/work")).removesuffix(":/work"))
        (work / "out" / "series.csv").symlink_to(work / "input.csv")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(adapter, "_docker", docker)
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match="series.csv as a regular file"):
        adapter.compute(*spei_request)


@pytest.mark.parametrize(
    ("versions", "match"),
    [
        ("name version\n", "no versions.tsv header"),
        ("name\tversion\nSPEI\n", "malformed version row"),
        ("name\tversion\nSPEI\t \n", "malformed version row"),
        ("name\tversion\nSPEI\t1.8.1\tjunk\n", "malformed version row"),
        ("name\tversion\nSPEI\t1.8.1\n", "no version for"),
    ],
)
def test_a_broken_versions_file_is_a_contract_error(monkeypatch: pytest.MonkeyPatch, versions: str, match: str) -> None:
    """The result records these versions, so a corrupt file must not become empty metadata at exit 0."""
    adapter = _adapter()

    def docker(*args: str, timeout: float = 0) -> subprocess.CompletedProcess[str]:
        if args[0] == "image":
            return subprocess.CompletedProcess(args, 0, "sha256:abc linux/arm64\n", "")
        work = Path(next(a for a in args if a.endswith(":/work")).removesuffix(":/work"))
        (work / "out" / "series.csv").write_text("time,value\n1981-01,0\n1981-02,0\n1981-03,0\n", encoding="utf-8")
        (work / "out" / "versions.tsv").write_text(versions, encoding="utf-8")
        (work / "out" / "warnings.txt").write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(adapter, "_docker", docker)
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match=match):
        adapter.compute(*spei_request)


def test_a_container_output_that_is_not_utf8_is_a_contract_error(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter()

    def docker(*args: str, timeout: float = 0) -> subprocess.CompletedProcess[str]:
        if args[0] == "image":
            return subprocess.CompletedProcess(args, 0, "sha256:abc linux/arm64\n", "")
        work = Path(next(a for a in args if a.endswith(":/work")).removesuffix(":/work"))
        (work / "out" / "series.csv").write_text("time,value\n1981-01,0\n1981-02,0\n1981-03,0\n", encoding="utf-8")
        (work / "out" / "versions.tsv").write_bytes(b"name\tversion\n\xff\xfe\t1\n")
        (work / "out" / "warnings.txt").write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(adapter, "_docker", docker)
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match="not UTF-8"):
        adapter.compute(*spei_request)


def test_an_all_missing_pet_series_gets_no_fit_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    case = "pet_tw48_0101"
    request = contract.read_request(FIXTURES / case / "request.json")
    inputs = adapters.read_inputs(FIXTURES, case)
    adapter = _adapter()
    rows = [f"{time},NA" for time in inputs["tas"][0]]
    monkeypatch.setattr(adapter, "_docker", _fake_docker(adapter, rows))
    assert adapter.compute(request, inputs)["warnings"] == ["R: a warning"]


def test_a_docker_command_that_hangs_is_a_contract_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(command: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    adapter = _adapter()
    monkeypatch.setattr(adapter.subprocess, "run", hang)
    spei_request = _spei_request()
    with pytest.raises(contract.ContractError, match="docker image did not finish"):
        adapter.compute(*spei_request)


# --- frozen outputs ---


@pytest.mark.parametrize("case", CASES)
def test_frozen_result_matches_the_request_the_mapping_and_the_script(case: str) -> None:
    request = contract.read_request(FIXTURES / case / "request.json")
    result, times, _ = adapters.read_expected(FIXTURES, case)  # verifies the output hash
    inputs = adapters.read_inputs(FIXTURES, case)  # verifies the input hashes
    call = (
        mapping.pet_call
        if request["index"] == "pet"
        else lambda p: mapping.standardized_call(request["index"], p, times)
    )
    assert result["effective_method"] == call(request["positions"])[1]
    assert (result["comparator"], result["version"]) == ("r_spei", "1.8.1")
    assert all(series_times == times for series_times, _ in inputs.values())
    # editing compute.R means rerunning every case
    assert (
        result["software"]["compute_r_sha256"] == hashlib.sha256((ADAPTER_DIR / "compute.R").read_bytes()).hexdigest()
    )


# R 4.6.1 on macOS made the committed fixtures and R 4.6.2 on Linux made these: the same SPEI, another libm.
# The largest difference seen is 3.6e-13.
REFERENCE_ATOL = 1e-12
# A reviewer's live rerun may use another architecture's libm; the same series record 1e-6 across machines
# (tests/fixture/spei_loglogistic/provenance.json). This bound catches a changed formula, not a last bit.
LIVE_RERUN_ATOL = 1e-6


@pytest.mark.parametrize(
    ("case", "reference", "row"),
    [
        ("spei_division_0101_glo_ubpwm_01", "r_spei_01", 0),
        ("spei_division_0101_glo_ubpwm_03", "r_spei_03", 0),
        ("spei_synthetic_glo_ubpwm_01", "r_synthetic_spei_01", None),
        ("spei_synthetic_glo_ubpwm_06", "r_synthetic_spei_06", None),
    ],
)
def test_frozen_log_logistic_cases_reproduce_the_committed_r_fixture(
    case: str, reference: str, row: int | None
) -> None:
    expected = np.load(REFERENCE / f"{reference}.npy")
    expected = expected if row is None else expected[row]
    _, _, values = adapters.read_expected(FIXTURES, case)
    np.testing.assert_allclose(values, expected, rtol=0, atol=REFERENCE_ATOL)  # NaN and Inf positions must agree


def test_synthetic_inputs_are_the_water_balance_the_committed_fixture_was_fitted_on() -> None:
    balance = np.load(REFERENCE / "synthetic_precip_mm.npy") - np.load(REFERENCE / "synthetic_pet_mm.npy")
    inputs = adapters.read_inputs(FIXTURES, "spei_synthetic_glo_ubpwm_01")
    np.testing.assert_array_equal(inputs["precip"][1], balance + 1000.0)
    assert not inputs["pet"][1].any()


def test_division_inputs_are_the_water_balance_the_committed_fixture_was_fitted_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    palmer = ROOT / "tests" / "fixture" / "palmer" / "0101"
    window = slice((1901 - 1895) * 12, (2023 - 1895) * 12)
    precip = np.load(palmer / "precips.npy").astype(float)[window] * 25.4
    fahrenheit = [float(str(v).split()[0]) for v in np.load(palmer / "temps.npy", allow_pickle=True)]
    monkeypatch.setattr(eto, "_native", None)  # the fixture was made on this path; the two leave last-bit differences
    pet = eto.eto_thornthwaite((np.array(fahrenheit)[window] - 32.0) * (5.0 / 9.0), 34.6624, 1901)
    # the PET here is this library's, so another platform may move its last bits
    values = adapters.read_inputs(FIXTURES, "spei_division_0101_glo_ubpwm_01")["precip"][1]
    np.testing.assert_allclose(values, precip - pet + 1000.0, rtol=1e-13, atol=0)


def _gamma_as_spei_fits_it(values: np.ndarray, scale: int, reference: np.ndarray) -> np.ndarray:
    """SPEI 1.8.1's gamma path, written out independently: fit on the `reference` steps, transform them all.

    Per calendar month: drop the zeros, take unbiased PWMs, apply Hosking's PELGAM approximations, and
    return qnorm of the fitted CDF. SPEI computes the zero share and then overwrites the mixed result.
    """
    sums = np.full(values.size, np.nan)
    sums[scale - 1 :] = np.lib.stride_tricks.sliding_window_view(values, scale).sum(axis=1)
    out = np.full(values.size, np.nan)
    for month in range(12):
        steps = np.arange(month, values.size, 12)
        steps = steps[np.isfinite(sums[steps])]
        sample = np.sort(sums[steps][reference[steps] & (sums[steps] > 0)])
        n = sample.size
        l1 = sample.mean()
        l2 = 2 * np.sum(np.arange(n) / (n - 1) * sample) / n - l1
        t = l2 / l1
        if t < 0.5:
            z = math.pi * t * t
            alpha = (1 - 0.3080 * z) / (z * (1 + z * (-0.05812 + 0.01765 * z)))
        else:
            z = 1 - t
            alpha = z * (0.7213 - 0.5947 * z) / (1 + z * (-2.1817 + 1.2113 * z))
        out[steps] = stats.norm.ppf(stats.gamma.cdf(sums[steps], alpha, scale=l1 / alpha))
    return out


@pytest.mark.parametrize(
    "case", ["spi_gamma_zeros_ubpwm", "spi_gamma_zeros_ubpwm_1991_2010", "spi_slice_0101_gamma_ubpwm"]
)
def test_frozen_gamma_cases_match_an_independent_fit(case: str) -> None:
    times, precip = adapters.read_inputs(FIXTURES, case)["precip"]
    positions = contract.read_request(FIXTURES / case / "request.json")["positions"]
    first, last = mapping.calibration_years(positions["calibration_period"])
    reference = np.array([first <= int(t[:4]) <= last for t in times])
    _, _, values = adapters.read_expected(FIXTURES, case)
    # lmom's Fortran PELGAM gives an alpha within 2e-8 of the same formulae in double precision: 2.6e-8 in z
    np.testing.assert_allclose(values, _gamma_as_spei_fits_it(precip, positions["scale"], reference), rtol=0, atol=1e-7)


def test_gamma_ignores_the_zero_share_so_every_zero_is_minus_infinity() -> None:
    precip = adapters.read_inputs(FIXTURES, "spi_gamma_zeros_ubpwm")["precip"][1]
    _, _, values = adapters.read_expected(FIXTURES, "spi_gamma_zeros_ubpwm")
    assert (precip == 0).any()
    np.testing.assert_array_equal(np.isneginf(values), precip == 0)


def test_pearson3_fits_the_positive_values_and_ignores_the_zero_share() -> None:
    precip = adapters.read_inputs(FIXTURES, "spi_pearson3_zeros_ubpwm")["precip"][1]
    _, _, values = adapters.read_expected(FIXTURES, "spi_pearson3_zeros_ubpwm")
    expected = np.empty_like(precip)
    for month in range(12):
        sample = precip[month::12]
        l1, l2, t3 = lmoments.samlmu(sample[sample > 0])[:3]
        parameters = lmoments.pelpe3(l1, l2, t3)
        expected[month::12] = stats.norm.ppf(lmoments.cdfpe3(sample, *parameters))
    for kind in (np.isneginf, np.isposinf, np.isnan):
        np.testing.assert_array_equal(kind(values), kind(expected))
    # this library refines PELPE3 where lmom uses Hosking's approximation: 2.3e-5 apart below |z| = 3, more
    # in the far tail. Applying the zero share would move every finite zero by at least 1.
    body = np.abs(values) < 3
    np.testing.assert_allclose(values[body], expected[body], rtol=0, atol=1e-4)
    assert (body & (precip == 0)).any()


@pytest.mark.parametrize("case", ["spei_synthetic_glo_pppwm_all_missing", "spei_synthetic_glo_ml_all_missing"])
def test_the_other_two_estimators_return_nothing_and_say_so(case: str) -> None:
    result, _, values = adapters.read_expected(FIXTURES, case)
    assert np.isnan(values).all()
    assert result["effective_method"]["fit_failure"] == "nan_every_value"
    assert result["warnings"] == ["SPEI returned no finite value (README.md)"]


def _month_lengths(times: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Days in each month, and the day of year SPEI takes as its middle."""
    starts = np.array(times, dtype="datetime64[M]")
    first_day = starts.astype("datetime64[D]")
    days = ((starts + 1).astype("datetime64[D]") - first_day).astype(int)
    day_of_year = (first_day - starts.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1
    return days, day_of_year + np.round(days / 2 - 1)  # R and NumPy both round halves to even


def test_frozen_thornthwaite_matches_the_closed_form() -> None:
    inputs = adapters.read_inputs(FIXTURES, "pet_tw48_0101")
    times, tas = inputs["tas"]
    result, _, values = adapters.read_expected(FIXTURES, "pet_tw48_0101")
    days, middle = _month_lengths(times)
    latitude = result["effective_method"]["latitude"] / 57.2957795
    declination = 0.4093 * np.sin(2 * math.pi * middle / 365 - 1.405)
    hours = 24 / math.pi * np.arccos(np.clip(-np.tan(latitude) * np.tan(declination), -1, 1))
    climatology = np.maximum(tas.reshape(-1, 12).mean(axis=0), 0)
    heat = np.sum((climatology / 5) ** 1.514)
    exponent = 6.75e-07 * heat**3 - 7.71e-05 * heat**2 + 0.01792 * heat + 0.49239
    expected = hours / 12 * days / 30 * 16 * (10 * np.maximum(tas, 0) / heat) ** exponent
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("case", ["pet_hg85_0101", "pet_da02_0101"])
def test_frozen_hargreaves_matches_the_closed_form(case: str) -> None:
    inputs = adapters.read_inputs(FIXTURES, case)
    times, tmin = inputs["tasmin"]
    tmax = inputs["tasmax"][1]
    result, _, values = adapters.read_expected(FIXTURES, case)
    days, middle = _month_lengths(times)
    latitude = result["effective_method"]["latitude"] / 57.2957795
    declination = 0.409 * np.sin(0.0172 * middle - 1.39)
    distance = 1 + 0.033 * np.cos(0.0172 * middle)
    sunset = np.arccos(-np.tan(latitude) * np.tan(declination))
    radiation = (
        37.6
        * distance
        * (sunset * np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(declination) * np.sin(sunset))
    )
    mean, spread = (tmin + tmax) / 2, tmax - tmin
    if case == "pet_hg85_0101":
        daily = 0.0023 * 0.408 * radiation * (mean + 17.8) * spread**0.5
    else:  # Droogers and Allen: a negative base is set to zero evapotranspiration
        base = spread - 0.0123 * inputs["pr"][1]
        daily = 0.0013 * 0.408 * radiation * (mean + 17) * np.maximum(base, 0) ** 0.76
    np.testing.assert_allclose(values, np.maximum(daily, 0) * days, rtol=1e-12, atol=0)


def test_a_missing_pet_input_stays_missing_in_the_frozen_output() -> None:
    """hargreaves given precipitation writes 0 where an input is missing; compute.R keeps the step missing."""
    case = "pet_tw48_missing_0101"
    times = adapters.read_inputs(FIXTURES, case)["tas"][0]
    _, _, values = adapters.read_expected(FIXTURES, case)
    expected = [i for i, label in enumerate(times) if label in ("1981-02", "1996-07")]
    assert np.flatnonzero(np.isnan(values)).tolist() == expected


# --- live reruns ---


def _image_present() -> bool:
    if shutil.which("docker") is None:
        return False
    image = "climate-indices-intercomparison-r-spei:1.8.1"
    command = ["docker", "image", "inspect", image]
    try:  # this runs at collection: a hung daemon must not hang the whole suite
        return subprocess.run(command, capture_output=True, check=False, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


needs_image = pytest.mark.skipif(
    not _image_present(), reason=f"the image is not built (see {ADAPTER_DIR / 'README.md'})"
)


def _run(request: Path, out: Path) -> dict[str, Any]:
    command = [sys.executable, str(ADAPTER_DIR / "adapter.py"), "run", str(request), str(out)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return contract.read_result(out / "result.json")


@needs_image
@pytest.mark.parametrize("case", CASES)
def test_live_rerun_matches_the_frozen_result(case: str, tmp_path: Path) -> None:
    result = _run(FIXTURES / case / "request.json", tmp_path)
    frozen_result, frozen_times, frozen = adapters.read_expected(FIXTURES, case)
    for key in ("version", "effective_method", "warnings"):
        assert result[key] == frozen_result[key], key
    # the image id changes with every rebuild and the platform with the host's architecture, which the value
    # tolerance covers; the package versions must not change
    ignored = dict.fromkeys(("image_id", "container_platform"))
    assert {**result["software"], **ignored} == {**frozen_result["software"], **ignored}
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(tmp_path, entry, name)
    assert times == frozen_times
    np.testing.assert_allclose(values, frozen, rtol=LIVE_RERUN_ATOL, atol=LIVE_RERUN_ATOL)


def _run_series(tmp_path: Path, index: str, positions: dict[str, Any], values: dict[str, list[float]]) -> np.ndarray:
    """One live request on 360 months of made-up values; return the output series."""
    request = {"schema_version": 1, "study": "gap", "unit": "synthetic", "index": index, "positions": positions}
    request["inputs"] = {
        name: {
            "path": f"{name}.csv",
            "sha256": contract.write_series(tmp_path / f"{name}.csv", _months(len(series), 1981), series),
            "units": "mm" if name in ("pr", "precip") else "degC",
        }
        for name, series in values.items()
    }
    contract.write_json(tmp_path / "request.json", request)
    result = _run(tmp_path / "request.json", tmp_path / "out")
    ((name, entry),) = result["outputs"].items()
    return np.asarray(contract.read_entry_series(tmp_path / "out", entry, name)[1])


@needs_image
@pytest.mark.parametrize("method", ["TW48", "HG85", "DA02"])
def test_live_missing_input_stays_missing_in_every_pet_method(method: str, tmp_path: Path) -> None:
    """hargreaves with Pre writes 0 where an input is missing; compute.R keeps the step missing."""
    levels = {"tas": 12.0, "tasmin": 5.0, "tasmax": 20.0, "pr": 40.0}
    values = {name: [levels[name]] * 24 for name in mapping.PET_INPUTS[method]}
    names = list(values)
    values[names[0]][3] = math.nan
    values[names[-1]][7] = math.nan
    out = _run_series(tmp_path, "pet", {"pet_method": method, "latitude": 35.0}, values)
    assert np.flatnonzero(np.isnan(out)).tolist() == [3, 7]


@needs_image
def test_live_a_missing_month_blanks_only_the_windows_that_hold_it(tmp_path: Path) -> None:
    precip = np.random.default_rng(1615).gamma(2.0, 30.0, 360)
    precip[100] = math.nan
    positions = POSITIONS | {"calibration_period": "1981/2010"}
    out = _run_series(tmp_path, "spi", positions, {"precip": precip.tolist()})
    assert np.flatnonzero(np.isnan(out)).tolist() == [0, 1, 100, 101, 102]
