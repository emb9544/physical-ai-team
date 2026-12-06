"""Hand-reviewed training links: every quote verbatim on its page, roles are ontology terms, a bad quote fails
loudly, and reviewed links (only those) skip the quote-names-the-dataset check."""

import json
from pathlib import Path

import pytest

from kdbagent import training as T
from kdbagent.ingest import ROLE, Paper, quote_names, training_facts

PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"
ROWS = json.loads(T.MANUAL.read_text())


def test_the_manual_file_has_the_approved_rows_and_roles():
    assert len(ROWS) == 52
    assert all(set(r) == {"paper", "model", "dataset", "role", "page", "quote"} for r in ROWS)
    assert all(r["role"] in ROLE for r in ROWS)
    assert "2510.13626" not in {r["paper"] for r in ROWS}
    assert all(len(r["quote"].split()) < 25 for r in ROWS)


@pytest.mark.parametrize("paper", sorted({r["paper"] for r in ROWS}))
def test_every_reviewed_quote_is_verbatim_on_its_page(paper):
    pdf = PAPERS / f"{paper}.pdf"
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")
    assert len(T.manual_facts(pdf)) == sum(r["paper"] == paper for r in ROWS)


def test_a_quote_that_is_not_on_its_page_fails_loudly(tmp_path):
    pdf = PAPERS / "2212.06817.pdf"
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")
    bad = tmp_path / "manual.json"
    bad.write_text(json.dumps([{"paper": "2212.06817", "model": "RT-1", "dataset": "RT-1 robot dataset",
                                "role": "pretraining", "page": 4,  # the quote is on page 7
                                "quote": "Our primary dataset consists of ∼130k robot demonstrations"}]))
    with pytest.raises(T.ManualQuoteError, match="not verbatim"):
        T.manual_facts(pdf, bad)
    bad.write_text(json.dumps([{"paper": "2212.06817", "model": "RT-1", "dataset": "RT-1 robot dataset",
                                "role": "training", "page": 7, "quote": "Our primary dataset"}]))
    with pytest.raises(T.ManualQuoteError, match="not a role term"):
        T.manual_facts(pdf, bad)


def test_only_reviewed_links_skip_the_dataset_name_check(monkeypatch, tmp_path):
    pdf = PAPERS / "2212.06817.pdf"
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")
    monkeypatch.chdir(tmp_path)  # no finder output here: only the reviewed rows
    facts, reviewed = training_facts(Paper(pdf, "sha"))
    assert [(f.entity, f.trained_on, f.role) for f in facts] == [("RT-1", "RT-1 robot dataset", "pretraining")]
    assert reviewed == {(facts[0].quote, "RT-1 robot dataset")}
    assert not quote_names(facts[0].quote, "RT-1 robot dataset")  # would be dropped without the review
