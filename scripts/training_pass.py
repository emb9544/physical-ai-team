"""Find what each paper's own models were trained on, by rules (no model calls):

    uv run python scripts/training_pass.py kdb/papers/<id>.pdf ...

Needs the paper's main facts cache (facts-cache/<id>.json) for its model facts. Writes
facts-cache/<id>.training.json, which `kdb ingest` reads. Run ingest over all papers twice: the second loop
resolves links whose dataset row another paper wrote later.
"""

import argparse
import json
import sys
from pathlib import Path

from kdbagent import training
from kdbagent.ingest import Fact


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("pdfs", nargs="+", type=Path)
    args = p.parse_args()
    for pdf in args.pdfs:
        cache = Path("facts-cache") / f"{pdf.stem}.json"
        facts = [Fact.model_validate(x) for x in json.loads(cache.read_text())] if cache.exists() else []
        r = training.find(pdf, facts)
        out = Path("facts-cache") / f"{pdf.stem}.training.json"
        out.write_text(json.dumps(r, indent=1))
        print(f"{pdf.stem}: own models {r['own_models']}; {len(r['links'])} links, {len(r['collections'])} "
              f"collection quotes, {len(r['datasets_left_out'])} datasets left out, {len(r['rejected'])} "
              f"sentences turned down -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
