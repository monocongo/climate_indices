"""Render the manuscript figures, tables and numbers ledger from committed result stores (REFIMPL-40, issue 1642).

    uv run python intercomparison/figures/make.py           # rewrite docs/research/reference-papers/manuscript-2/
    uv run python intercomparison/figures/make.py --check   # exit 1 if a committed output differs

Nothing here computes an index: each ``m2_*`` module reads stored results and writes one table
(a LaTeX ``tabular`` fragment) or one figure (PDF). Every number a table shows goes into the
ledger, ``numbers.json`` and ``numbers.tex``. A run replaces ``figures/`` and ``tables/`` under
the output directory, so keep no hand-written files there.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline import ROOT, Ledger, study31, study37  # noqa: E402

OUT = ROOT / "docs/research/reference-papers/manuscript-2"
GENERATED = ("figures", "tables", "numbers.json", "numbers.tex")  # what a run writes; the rest is hand-written
MODULES = (
    "m2_evidence",
    "m2_table1_implementations",
    "m2_table2_hypotheses",
    "m2_table3_first_stage",
    "m2_table4_agreement",
    "m2_table5_pdi_per_process",
    "m2_matched_inputs",
    "m2_jonking93",
    "m2_table6_parity",
    "m2_table7_performance",
    "m2_fig1_stage_chain",
    "m2_fig2_months_from_end",
    "m2_fig3_max_d_ecdf",
    "m2_fig4_divergence_rate",
    "m2_fig5_performance_grid",
    "m2_fig_conus_drought_month",
    "m2_fig_conus_division_difference",
    "m2_fig_division_0101_divergence",
    "m2_recursion_tables",
    "m2_worked_examples",
    "m2_prose",
)


def build(out: Path) -> None:
    ledger = Ledger()
    study31(ledger)  # refuse mismatched stores before anything is rendered
    study37(ledger)
    for name in MODULES:
        importlib.import_module(name).render(out, ledger)
    ledger.write(out)


def differences(committed: Path, fresh: Path) -> list[str]:
    """Generated paths that either directory lacks or that differ in bytes; dotfiles are ignored."""

    def files(root: Path) -> set[str]:
        return {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and not path.name.startswith(".") and path.relative_to(root).parts[0] in GENERATED
        }

    names = sorted(files(committed) | files(fresh))
    return [
        name
        for name in names
        if not ((committed / name).is_file() and (fresh / name).is_file())
        or (committed / name).read_bytes() != (fresh / name).read_bytes()
    ]


def _install(fresh: Path, out: Path) -> None:
    """Keep the old outputs beside the staged ones until every rename succeeds."""
    out.mkdir(exist_ok=True)
    with ExitStack() as rollback:
        for name in GENERATED:
            source, target = fresh / name, out / name
            if target.exists():
                if target.is_dir() != source.is_dir():
                    raise SystemExit(f"unexpected output type: {target}")
                backup = target.rename(fresh.parent / f"old-{name}")
                rollback.callback(backup.rename, target)
            source.rename(target)
            rollback.callback(target.rename, source)
        rollback.pop_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the committed outputs; write nothing")
    parser.add_argument("--out", type=Path, default=OUT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.out != OUT and not args.check:
        parser.error("--out is only for --check: a run deletes figures/ and tables/ under it")
    if not args.check and (OUT.resolve() != OUT or any((OUT / name).is_symlink() for name in GENERATED)):
        raise SystemExit(f"refusing to write through a symlink under or leading to {OUT}")
    # Renames need the same filesystem. A check also works in a read-only checkout.
    with tempfile.TemporaryDirectory(dir=None if args.check else OUT.parent) as tmp:
        fresh = Path(tmp) / "manuscript-2"
        build(fresh)
        if not args.check:
            _install(fresh, OUT)
            return 0
        stale = differences(args.out, fresh)
    if stale:
        print(f"stale under {args.out}; run make.py: {', '.join(stale)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
