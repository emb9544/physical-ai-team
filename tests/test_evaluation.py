
from kdbagent import evaluation
from kdbagent.ingest import Fact


def test_complete_sentence():
    quote = "CALVIN is a robotics benchmark."

    assert evaluation.sentence_format_ok(quote) is True


def test_incomplete_sentence():
    quote = "CALVIN is a robotics benchmark"

    assert evaluation.sentence_format_ok(quote) is False


def test_empty_sentence():
    assert evaluation.sentence_format_ok("") is False


def test_evaluate_facts(monkeypatch):
    good_fact = Fact(
        quote="CALVIN is a benchmark.",
        page=1,
        entity="CALVIN",
        kind="benchmark",
        sentence="CALVIN evaluates robotics tasks.",
    )

    bad_fact = Fact(
        quote="This quote is not in the paper.",
        page=1,
        entity="CALVIN",
        kind="benchmark",
        sentence="This statement is unsupported.",
    )

    # Simulate the PDF checker without calling the AI API.
    def fake_problems_with(chunk, facts):
        if facts[0].quote == bad_fact.quote:
            return ["Quote not found"]
        return []

    monkeypatch.setattr(
        evaluation, "problems_with", fake_problems_with
    )

    reviews = evaluation.evaluate_facts(
        chunk=None,
        facts=[good_fact, bad_fact],
    )

    assert len(reviews) == 2
    assert reviews[0].quote_on_page is True
    assert reviews[1].quote_on_page is False
