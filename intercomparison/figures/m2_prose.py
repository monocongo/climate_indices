"""Shorter forms, for the manuscript prose, of quantities the tables and figures print in full. Runs last."""

from pathlib import Path

from _pipeline import Ledger, sig

# Decimal places in prose. One, unless rounding that far would hide the value.
PLACES = {
    "conus-pdsi-mad-max": 1,
    "conus-pdsi-mad-median": 1,
    "conus-pdsi-mad-min": 1,
    "conus-pdsi-r-median": 2,
    "diverge-max-abs-diff": 1,
    "h3-share-percent": 1,
    "nclimdiv-pooled-median": 3,
    "agree-library-python-pdsi--jonking93-pdsi-mae": 2,
    "agree-library-python-pdsi--nclimdiv-pdsi-max-d": 1,
    "perf-divisions-block-python": 1,
    "perf-divisions-vectorization-rust": 1,
    "perf-grid-block-compiled": 1,
    "perf-pdi-f": 1,
    "perf-sibada": 1,
}
SHARES = ("diverge-rate", "diverge-rate-min", "diverge-h5-rate")  # stored as fractions, printed as percentages
SCIENTIFIC = (
    "fidelity-before-flush-max-diff",
    "fidelity-stage-max-diff",
    "h1a-z-max-d",
    "machine-max",
    "parity-linux-x86-64-max-abs",
    "parity-linux-x86-64-max-rel",
)


def render(out: Path, ledger: Ledger) -> None:  # NOSONAR (S1172) make.py calls render(out, ledger) on every module
    """Register rounded ``-short`` forms of the prose entries; ``out`` is unused by this module."""
    for key in (*PLACES, *SHARES, *SCIENTIFIC):
        if key not in ledger.entries:
            raise SystemExit(f"missing ledger key {key!r}")
        if f"{key}-short" in ledger.entries:
            raise SystemExit(f"duplicate ledger key {key!r}-short")
    texts = {key: f"{ledger.entries[key]['value']:.{places}f}" for key, places in PLACES.items()}
    texts |= {key: f"{100 * ledger.entries[key]['value']:.1f}" for key in SHARES}
    texts |= {key: sig(ledger.entries[key]["value"], 2) for key in SCIENTIFIC}
    for key, text in texts.items():
        ledger.entries[f"{key}-short"] = ledger.entries[key] | {"text": text}
