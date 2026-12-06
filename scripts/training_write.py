"""Write only the training links of papers into a kDB and its lake: the finder's output
(facts-cache/<id>.training.json) plus the hand-reviewed rows in scripts/training_manual.json. No model calls.

    uv run python scripts/training_write.py --config <kdb.toml> --kdb <bundle> kdb/papers/<id>.pdf ...

A reviewed quote that is not verbatim on its page stops the run with an error. With --report, it then prints
every trained_on link that was skipped because no dataset row exists (here or in the lake), grouped by dataset,
with the models that want it.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from kdbagent import lake as KL
from kdbagent.ingest import check, register, training_facts, write_rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--kdb", type=Path, required=True)
    p.add_argument("--report", action="store_true", help="list the links skipped for want of a dataset row")
    p.add_argument("pdfs", nargs="+", type=Path)
    args = p.parse_args()
    ctx = KL.open_context(args.config, args.kdb)
    errors = 0
    skipped: list[dict] = []
    try:
        for pdf in args.pdfs:
            paper = register(ctx, pdf)
            facts, reviewed = training_facts(paper)
            rows = write_rows(ctx, paper, facts, reviewed=reviewed, skipped=skipped)
            done = check(ctx, rows)
            print(f"{pdf.stem}: {len(facts)} facts, {len(rows)} rows written")
            for problem in done.errors + done.warnings:
                print(f"  {problem.level} {problem.rule} {problem.path}: {problem.message}")
            errors += len(done.errors)
    finally:
        ctx.lake.close()
    if args.report:
        print(report(skipped))
    return 1 if errors else 0


def report(skipped: list[dict]) -> str:
    """The skipped links grouped by dataset key: its names, then each model that wants it (paper, page)."""
    by_key: dict[str, list[dict]] = defaultdict(list)
    for s in skipped:
        by_key[s["dataset_key"]].append(s)
    if not by_key:
        return "no trained_on link was skipped for want of a dataset row"
    lines = [f"{len(skipped)} link(s) skipped for want of a dataset row, {len(by_key)} dataset(s):"]
    for key in sorted(by_key):
        names = sorted({s["dataset"] for s in by_key[key]})
        lines.append(f"  {' / '.join(names)}  [{key}]")
        wants = sorted({(s["model"], s["paper"]) for s in by_key[key]})
        for model, paper in wants:
            pages = sorted({s["page"] for s in by_key[key] if (s["model"], s["paper"]) == (model, paper)})
            lines.append(f"    {model} ({paper}, p{', p'.join(map(str, pages))})")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
