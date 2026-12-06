"""History: an old history.sqlite is migrated without losing rows, every new field is stored, --paper filters."""

import json
import sqlite3
from types import SimpleNamespace

from kdbagent import history as hist
from kdbagent.ask import Answer, Claim

OLD_SCHEMA = """CREATE TABLE history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, asked_at TEXT, question TEXT, answerable INTEGER,
    answer_json TEXT, kdb_version TEXT, saved_iri TEXT)"""

ROW = "https://data.aegean.ai/vla/team-x/datasets/calvin"
REF = {"sha256": "abc", "page": 2, "bbox": [1, 2, 3, 4], "quote": "CALVIN includes 24 hours of play data."}


def _cites(paper="2112.03227"):
    return [{"text": "CALVIN has 24 hours of data.", "row": ROW, "title": "CALVIN",
             "refs": [{"paper": paper, "page": 2, "bbox": REF["bbox"], "text": REF["quote"], "ref": REF}]}]


def _answer():
    return Answer(answerable=True, claims=[Claim(text="CALVIN has 24 hours of data.", object=ROW, evidence=[0])])


def test_old_file_is_migrated_and_keeps_its_rows(tmp_path):
    db = tmp_path / "history.sqlite"
    con = sqlite3.connect(db)
    con.execute(OLD_SCHEMA)
    con.execute("INSERT INTO history (asked_at, question, answerable, answer_json, kdb_version) VALUES (?,?,?,?,?)",
                ("2026-12-01T00:00:00+00:00", "old question", 1, _answer().model_dump_json(), "abc123"))
    con.commit()
    con.close()

    hist._db(db).close()

    con = sqlite3.connect(db)
    cols = {r[1] for r in con.execute("PRAGMA table_info(history)")}
    rows = con.execute("SELECT question, kdb_version, model FROM history").fetchall()
    con.close()
    assert set(hist.COLUMNS) <= cols
    assert rows == [("old question", "abc123", None)]


def test_record_stores_model_tokens_snapshot_conversation_and_citations(tmp_path):
    db = tmp_path / "history.sqlite"
    usage = SimpleNamespace(input_tokens=1200, output_tokens=80, requests=3)
    convo = json.dumps([{"kind": "request", "parts": [{"content": "q"}]}])
    n = hist.record(db, "What is CALVIN?", _answer(), "abc123", model="openai/gpt-4o-mini", usage=usage,
                    snapshot=30, conversation_json=convo, cites=_cites())
    con = sqlite3.connect(db)
    row = con.execute("SELECT model, input_tokens, output_tokens, requests, lake_snapshot, conversation_json, "
                      "citations_json, cited_papers, kdb_version FROM history WHERE id = ?", (n,)).fetchone()
    con.close()
    model, tin, tout, req, snap, cj, cites, papers, ver = row
    assert (model, tin, tout, req, snap, ver) == ("openai/gpt-4o-mini", 1200, 80, 3, 30, "abc123")
    assert json.loads(cj)[0]["kind"] == "request"
    stored = json.loads(cites)
    assert stored[0]["refs"][0]["paper"] == "2112.03227" and stored[0]["refs"][0]["page"] == 2
    assert stored[0]["refs"][0]["text"] == REF["quote"]
    assert papers.split() == ["2112.03227"]


def test_history_paper_lists_only_answers_citing_that_paper(tmp_path, capsys):
    db = tmp_path / "history.sqlite"
    hist.record(db, "about calvin", _answer(), "v", cites=_cites("2112.03227"))
    hist.record(db, "about octo", _answer(), "v", cites=_cites("2405.12213"))
    hist.record(db, "unanswerable", Answer(answerable=False, note="none"), "v")

    hist.show_history(db, "2112.03227")
    out = capsys.readouterr().out
    assert "about calvin" in out and "about octo" not in out and "unanswerable" not in out

    hist.show_history(db, "2112.0322")  # a prefix of an id is not that id
    assert "no answers cite" in capsys.readouterr().out

    hist.show_history(db)
    out = capsys.readouterr().out
    assert "about calvin" in out and "about octo" in out and "unanswerable" in out


def test_backfill_rebuilds_citations_of_old_rows(tmp_path):
    db = tmp_path / "history.sqlite"
    con = sqlite3.connect(db)
    con.execute(OLD_SCHEMA)
    con.execute("INSERT INTO history (asked_at, question, answerable, answer_json, kdb_version) VALUES (?,?,?,?,?)",
                ("t", "old", 1, _answer().model_dump_json(), "v"))
    con.commit()
    con.close()

    class Tools:  # stands in for KdbTools over a lake with one paper and one dataset row
        def query_objects(self, cls, where, limit):
            return [{"media": "abc", "arxiv_id": "2112.03227"}]

        def get_object(self, iri):
            return {"iri": ROW, "title": "CALVIN", "evidence": json.dumps([REF])}

    assert hist.needs_backfill(db)
    assert hist.backfill_citations(db, Tools()) == 1
    assert not hist.needs_backfill(db)
    con = sqlite3.connect(db)
    papers, flag = con.execute("SELECT cited_papers, citations_backfilled FROM history").fetchone()
    con.close()
    assert papers.split() == ["2112.03227"] and flag == 1
