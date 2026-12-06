"""Write only the training links of papers into a kDB and its lake: the finder's output
(facts-cache/<id>.training.json) plus the hand-reviewed rows in scripts/training_manual.json. No model calls.

    uv run python scripts/training_write.py --config <kdb.toml> --kdb <bundle> kdb/papers/<id>.pdf ...

A reviewed quote that is not verbatim on its page stops the run with an error.
"""

import argparse
import sys
from pathlib import Path

from kdbagent import lake as KL
from kdbagent.ingest import check, register, training_facts, write_rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--kdb", type=Path, required=True)
    p.add_argument("pdfs", nargs="+", type=Path)
    args = p.parse_args()
    ctx = KL.open_context(args.config, args.kdb)
    errors = 0
    try:
        for pdf in args.pdfs:
            paper = register(ctx, pdf)
            facts, reviewed = training_facts(paper)
            rows = write_rows(ctx, paper, facts, reviewed=reviewed)
            done = check(ctx, rows)
            print(f"{pdf.stem}: {len(facts)} facts, {len(rows)} rows written")
            for problem in done.errors + done.warnings:
                print(f"  {problem.level} {problem.rule} {problem.path}: {problem.message}")
            errors += len(done.errors)
    finally:
        ctx.lake.close()
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
