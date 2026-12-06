"""History, citations and --show for `kdb ask`."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PAPER = "https://kdb.aegean.ai/vla/classes/paper"
ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"


def entries(row: dict | None) -> list[dict]:
    """The evidence list of a row, whether the lake hands it back parsed or as JSON text."""
    ev = (row or {}).get("evidence") or []
    if isinstance(ev, str):
        ev = json.loads(ev)
    return [json.loads(e) if isinstance(e, str) else e for e in ev]


def kdb_version(root: Path) -> str:
    def git(*args):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    return (git("rev-parse", "--short", "HEAD") or "no-commit") + ("+dirty" if git("status", "--porcelain") else "")


def citations(tools, out) -> list[dict]:
    """One dict per claim: its text, its row, and the cited evidence with paper, page and quote or value."""
    by_sha = {p.get("media"): p.get("arxiv_id") for p in tools.query_objects(PAPER, None, 1000)}
    result = []
    for c in out.claims:
        row = tools.get_object(c.object)
        ents = entries(row)
        refs = []
        for i in c.evidence:
            e = ents[i]
            refs.append({"paper": by_sha.get(e.get("sha256"), (e.get("sha256") or "")[:8]),
                         "page": e.get("page"), "bbox": e.get("bbox"),
                         "text": e.get("quote") or e.get("value") or "", "ref": e})
        result.append({"text": c.text, "row": c.object, "title": (row or {}).get("title"), "refs": refs})
    return result


def print_answer(cites: list[dict], out) -> None:
    if not out.answerable:
        print("The lake does not contain an answer to this question.")
        if out.note:
            print(f"Missing: {out.note}")
        return
    for n, c in enumerate(cites, 1):
        print(f"{n}. {c['text']}")
        for r in c["refs"]:
            text = r["text"] if len(r["text"]) < 170 else r["text"][:167] + "..."
            print(f"     [{r['paper']} p.{r['page']}] {text}")
    if out.note:
        print(f"Note: {out.note}")


def show(root: Path, cites: list[dict]) -> None:
    """Render each cited page with a red box on the cited region, and open the images."""
    import pdfplumber
    folder = Path(tempfile.mkdtemp(prefix="kdb-show-"))
    for n, c in enumerate(cites, 1):
        for k, r in enumerate(c["refs"], 1):
            pdf = root / "annotated" / f"{r['paper']}.pdf"
            if not pdf.exists():
                pdf = root / "papers" / f"{r['paper']}.pdf"
            if not pdf.exists() or not r["page"] or not r["bbox"]:
                print(f"   (cannot show {r['paper']} p.{r['page']})")
                continue
            with pdfplumber.open(pdf) as doc:
                page = doc.pages[r["page"] - 1]
                x0, y0, x1, y1 = r["bbox"]
                im = page.to_image(resolution=100)
                im.draw_rect((x0, page.height - y1, x1, page.height - y0), fill=(255, 0, 0, 40),
                             stroke=(255, 0, 0, 255), stroke_width=3)
                path = folder / f"claim{n}-{k}-{r['paper']}-p{r['page']}.png"
                im.save(str(path))
            print(f"   image: {path}")
            subprocess.run(["open", str(path)], check=False)  # macOS


# Every column the history keeps. Older files are migrated by adding the missing columns, so no row is lost.
COLUMNS = {
    "asked_at": "TEXT", "question": "TEXT", "answerable": "INTEGER", "answer_json": "TEXT",
    "kdb_version": "TEXT",        # git commit of the kDB (with +dirty if it had uncommitted changes)
    "saved_iri": "TEXT",          # the analyses row, when the answer was saved with --save
    "model": "TEXT",              # the model name from kdb.toml
    "input_tokens": "INTEGER", "output_tokens": "INTEGER", "requests": "INTEGER",
    "lake_snapshot": "INTEGER",   # the DuckLake snapshot the answer read
    "conversation_json": "TEXT",  # every message of the run: prompts, tool calls, tool results, answer
    "citations_json": "TEXT",     # every citation: claim, row, paper, page, bbox, quote or value
    "cited_papers": "TEXT",       # the arXiv ids the citations name, as ' id1 id2 ', for --paper
    "citations_backfilled": "INTEGER",  # 1 when citations were rebuilt later from the lake, not at ask time
}


def _db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                + ", ".join(f"{c} {t}" for c, t in COLUMNS.items()) + ")")
    have = {r[1] for r in con.execute("PRAGMA table_info(history)")}
    for c, t in COLUMNS.items():
        if c not in have:
            con.execute(f"ALTER TABLE history ADD COLUMN {c} {t}")
    con.commit()
    return con


def _papers_cell(cites: list[dict]) -> str:
    ids = sorted({r["paper"] for c in cites for r in c["refs"] if r.get("paper")})
    return " " + " ".join(ids) + " " if ids else " "


def _cites_json(cites: list[dict]) -> str:
    return json.dumps([{**c, "refs": [{k: v for k, v in r.items() if k != "ref"} | {"sha256": r["ref"].get("sha256")}
                                      for r in c["refs"]]} for c in cites])


def record(path: Path, question: str, out, version: str, *, model: str | None = None, usage=None,
           snapshot: int | None = None, conversation_json: str | None = None,
           cites: list[dict] | None = None) -> int:
    cites = cites or []
    con = _db(path)
    cur = con.execute(
        "INSERT INTO history (asked_at, question, answerable, answer_json, kdb_version, model, input_tokens, "
        "output_tokens, requests, lake_snapshot, conversation_json, citations_json, cited_papers, "
        "citations_backfilled) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), question, int(out.answerable),
         out.model_dump_json(), version, model,
         getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
         getattr(usage, "requests", None), snapshot, conversation_json, _cites_json(cites), _papers_cell(cites)))
    con.commit()
    n = cur.lastrowid
    con.close()
    return n


def mark_saved(path: Path, n: int, iri: str) -> None:
    con = _db(path)
    con.execute("UPDATE history SET saved_iri = ? WHERE id = ?", (iri, n))
    con.commit()
    con.close()


def needs_backfill(path: Path) -> bool:
    """True when some answered question predates citations_json."""
    con = _db(path)
    n = con.execute("SELECT count(*) FROM history WHERE citations_json IS NULL AND answerable = 1").fetchone()[0]
    con.close()
    return n > 0


def backfill_citations(path: Path, tools) -> int:
    """Rebuild citations for rows recorded before citations_json existed, from the lake as it is now.

    They are marked citations_backfilled = 1: the rows they cite may have changed since the question was asked."""
    from .ask import Answer
    con = _db(path)
    todo = con.execute("SELECT id, answer_json FROM history WHERE citations_json IS NULL").fetchall()
    for n, js in todo:
        out = Answer.model_validate_json(js)
        try:
            cites = citations(tools, out) if out.answerable else []
        except (IndexError, TypeError):  # a cited row or entry is gone now
            cites = []
        con.execute("UPDATE history SET citations_json = ?, cited_papers = ?, citations_backfilled = 1 "
                    "WHERE id = ?", (_cites_json(cites), _papers_cell(cites), n))
    con.commit()
    con.close()
    return len(todo)


def show_history(path: Path, paper: str | None = None) -> None:
    """Every earlier question, or with paper only those whose answer cites that arXiv id."""
    con = _db(path)
    sql = ("SELECT id, asked_at, question, answerable, answer_json, kdb_version, saved_iri, model, input_tokens, "
           "output_tokens, lake_snapshot, citations_json, citations_backfilled FROM history")
    params: tuple = ()
    if paper:
        sql += " WHERE cited_papers LIKE ?"
        params = (f"% {paper} %",)
    rows = con.execute(sql + " ORDER BY id", params).fetchall()
    con.close()
    if not rows:
        print(f"no answers cite {paper}" if paper else "no questions asked yet")
    for n, at, q, ok, js, ver, saved, model, tin, tout, snap, cj, backfilled in rows:
        meta = [f"kDB {ver}", f"lake snapshot {snap}" if snap is not None else "lake snapshot ?",
                model or "model ?", f"tokens {tin}+{tout}" if tin is not None else "tokens ?"]
        print(f"#{n}  {at}  " + "  ".join(meta) + (f"  saved: {saved}" if saved else ""))
        print(f"   Q: {q}")
        if not ok:
            print("   (the lake had no answer)")
            continue
        cites = json.loads(cj) if cj else None
        if cites and backfilled:
            print("   (citations rebuilt later from the lake as it is now; the cited entries may have moved since)")
        if cites:
            for c in cites:
                print(f"   - {c['text']}")
                for r in c["refs"]:
                    print(f"       [{r['paper']} p.{r['page']}] {str(r['text'])[:110]}")
        else:
            for c in json.loads(js)["claims"]:
                print(f"   - {c['text']}")


def save(ctx, question: str, out, cites: list[dict]) -> str:
    """File the answer back as an analyses row whose evidence is the evidence it cites."""
    from kdb_tools.actions.objects import UpsertObjects
    refs, seen = [], set()
    for c in cites:
        for r in c["refs"]:
            key = json.dumps(r["ref"], sort_keys=True)
            if key not in seen:
                seen.add(key)
                refs.append(r["ref"])
    iri = f"{ctx.iri_base}analyses/{hashlib.sha1(question.encode()).hexdigest()[:10]}"
    row = {"iri": iri, "title": question[:120], "question": question,
           "answer": " ".join(c.text for c in out.claims),
           "drew_on": sorted({c.object for c in out.claims}), "evidence": refs}
    params = {"class_iri": ANALYSIS, "rows": [row]}
    plan = UpsertObjects().dry_run(ctx, params)
    UpsertObjects().submit(ctx, params, plan)
    return iri