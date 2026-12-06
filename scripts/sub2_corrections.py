"""Submission 2 lake edits, as logged actions: three result corrections, then one contested row.

  python scripts/sub2_corrections.py --config kdb.toml --kdb kdb corrections [--dry-run]
  python scripts/sub2_corrections.py --config kdb.toml --kdb kdb contested [--dry-run]

corrections: DeleteObjects on two real-robot results filed as LIBERO/SIMPLER (Dita 63.8, SpatialVLA 72.7) and an
UpsertObjects patch setting NORA 87.9's task to manipulation (it averages all four LIBERO suites), and
DeleteObjects on three model rows that are categories ("VLA", "VLAs", "VLA models"); ingest now skips such names. The facts-cache,
DROP_FACTS and RESULT_FIXES carry the same corrections, so a clean rebuild does not bring the two rows back.

contested: the OpenVLA-OFT paper's claim that LIBERO tasks follow language (2502.19645 p23) disputed by LIBERO-Plus's
findings that OpenVLA-OFT keeps its success without valid language (p5) and fails on replaced targets (p6). The
evidence indexes are found by quote on models/openvla-oft, so run it after ingesting both papers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdb_tools.tools import KdbTools  # noqa: E402
from kdbagent import lake as KL  # noqa: E402

RESULT = "https://kdb.aegean.ai/vla/classes/result"
CONTESTED = "https://kdb.aegean.ai/vla/classes/contested"
REASON = "real-robot result mislabelled as LIBERO/SIMPLER, found while reading LIBERO-Plus"
WRONG = ["results/2503.19757/dita/libero-manipulation-franka-panda-none-14c566",
         "results/2501.15830/spatialvla/simpler-manipulation-widowx-250-none-f3d079"]
NORA = "results/2504.19854/nora/libero-long-horizon-manipulation-franka-panda-none-59c9f3"
TASK = "https://kdb.aegean.ai/robotics/tasks/manipulation"
MODEL = "https://kdb.aegean.ai/vla/classes/model"
JUNK_REASON = "generic category extracted as a model, found while reading LIBERO-Plus"
JUNK = ["models/vla", "models/vlas", "models/vla-models"]  # no link, result or contested row names them

CLAIM = ("2502.19645", 23, "In addition, we find that FiLM has little effect on task performance in LIBERO")
DISPUTED = [("2510.13626", 5, "Surprisingly, even without any valid language input, the performance of OpenVLA-OFT"),
            ("2510.13626", 6, "In tasks with replaced targets, the model")]


def evidence(row: dict) -> list[dict]:
    ev = row.get("evidence") or []
    return json.loads(ev) if isinstance(ev, str) else list(ev)


def index_of(refs: list[dict], page: int, start: str) -> int:
    """The one evidence entry on this page whose quote starts so (the quotes are distinct enough; the sha may be
    the paper's or its annotated copy's)."""
    hits = [i for i, r in enumerate(refs) if r.get("page") == page
            and " ".join(r.get("quote", "").split()).startswith(start)]
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} evidence entries on p{page} start with {start!r}; want exactly 1")
    return hits[0]


def corrections(ctx) -> list[tuple[str, dict]]:
    base = ctx.iri_base
    return [("DeleteObjects", {"class_iri": RESULT, "iris": [base + i for i in WRONG], "reason": REASON}),
            ("UpsertObjects", {"class_iri": RESULT, "rows": [{"iri": base + NORA, "task": TASK}]}),
            ("DeleteObjects", {"class_iri": MODEL, "iris": [base + i for i in JUNK], "reason": JUNK_REASON})]


def contested(ctx, kt: KdbTools) -> list[tuple[str, dict]]:
    oft = ctx.iri_base + "models/openvla-oft"
    row = kt.get_object(oft)
    if row is None:
        raise SystemExit(f"{oft} is not in the lake")
    refs = evidence(row)
    at = [index_of(refs, page, start) for _, page, start in [CLAIM] + DISPUTED]
    out = {"iri": ctx.iri_base + "contested/openvla-oft-libero-language-following",
           "claim": f"{oft}#evidence/{at[0]}",
           "disputed_by": [f"{oft}#evidence/{i}" for i in at[1:]],
           "evidence": [refs[i] for i in at]}
    return [("UpsertObjects", {"class_iri": CONTESTED, "rows": [out]})]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["corrections", "contested"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--kdb", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    ctx = KL.open_context(a.config, a.kdb)
    kt = KdbTools(ctx.root, ctx=ctx)
    actions = corrections(ctx) if a.step == "corrections" else contested(ctx, kt)
    for name, params in actions:
        print(name, json.dumps(params, indent=1, ensure_ascii=False))
        got = kt.dry_run(name, params) if a.dry_run else kt.submit(name, params)
        print("  ->", json.dumps(got, ensure_ascii=False)[:400] if a.dry_run else got)
    return 0


if __name__ == "__main__":
    sys.exit(main())
