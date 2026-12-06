"""The ask agent's number check, its retries, the last try's dropping of failed claims and its search cap, with a scripted model: no model calls."""

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import ask

DROID = "https://data.aegean.ai/vla/team-ai-01/datasets/droid"
ROW = {"iri": DROID, "title": "DROID", "description": "x" * 500,
       "evidence": [{"page": 4, "quote": "DROID consists of 76k successful episodes; roughly 16k trajectories were "
                                         "labeled as not successful"},
                    {"page": 9, "quote": "RDT-1B is pre-trained on 1M+ trajectories from 46 datasets"},
                    {"page": 5, "quote": "DROID has a large diversity of scenes, tasks and objects"}]}


class Tools:
    root = "."

    def get_object(self, iri):
        return ROW if iri == DROID else None

    def query_objects(self, cls, where, limit):
        return [dict(ROW, iri=f"{DROID}-{i}") for i in range(30)] if cls.endswith("/dataset") else []


@pytest.mark.parametrize("text, values", [
    ("about 76,000 episodes and 16k more", {76000, 16000}),
    ("RDT-1B, GR00T N1, π0, RT-1-X and LIBERO-90", set()),
    ("1M+ trajectories, 1 million in all, 1.5B parameters", {1e6, 1.5e9}),
    ("97.1% on LIBERO and 5-15% gains", {97.1, 5, 15}),
])
def test_numbers(text, values):
    assert set(ask.numbers(text)) == values


def script(*turns):
    """A model that plays the given turns in order: each a list of (tool name, args)."""
    turns, seen = list(turns), []

    def play(messages, info):
        seen.append(messages)
        return ModelResponse(parts=[ToolCallPart(n, a) for n, a in turns.pop(0)])
    return FunctionModel(play), seen


def claim(text, ev=(0,)):
    return ("final_result", {"answerable": True, "claims": [{"text": text, "object": DROID, "evidence": list(ev)}]})


@pytest.mark.parametrize("text, ev", [
    ("DROID has about 76,000 successful episodes and 16,000 failed ones.", (0,)),
    ("RDT-1B is pretrained on over 1 million trajectories from 46 datasets.", (1,)),
])
def test_numbers_written_differently_pass(text, ev):
    model, _ = script([claim(text, ev)])
    assert ask.make_agent(model).run_sync("q", deps=Tools()).output.claims[0].text == text


def claims(*pairs):
    return ("final_result", {"answerable": True, "claims": [{"text": t, "object": DROID, "evidence": list(e)}
                                                             for t, e in pairs]})


GOOD, BAD = ("DROID has 76k successful episodes.", (0,)), ("DROID has 564 scenes.", (0,))


def test_a_bad_claim_is_sent_back_before_the_last_try():
    model, seen = script([claims(GOOD, BAD)], [claims(GOOD, ("DROID covers diverse scenes and tasks.", (2,)))])
    out = ask.make_agent(model).run_sync("q", deps=Tools()).output
    assert len(out.claims) == 2 and out.note == ""
    retry = next(p for m in seen[1] for p in m.parts if p.part_kind == "retry-prompt")
    assert "564" in retry.content and "its own claim citing that row" in retry.content


def test_the_last_try_drops_the_claims_that_fail_and_keeps_the_rest():
    model, _ = script(*[[claims(GOOD, BAD, ("DROID is cited.", (7,)), ("DROID covers 52 buildings.", (2,)))]] * 3)
    out = ask.make_agent(model).run_sync("q", deps=Tools()).output
    assert out.answerable and [c.text for c in out.claims] == [GOOD[0]]
    assert out.note == ("Dropped 3 claim(s) whose evidence did not pass the check "
                        "(no such evidence entry, number not in the cited quote).")


def test_with_no_claim_left_the_answer_is_refused():
    model, _ = script(*[[claims(BAD)]] * 3)
    out = ask.make_agent(model).run_sync("q", deps=Tools()).output
    assert not out.answerable and out.claims == [] and "No claim was left" in out.note


@pytest.mark.parametrize("c, reason", [
    (ask.Claim(text="x", object=DROID, evidence=[5]), "no such evidence entry"),
    (ask.Claim(text="DROID has 76k and 1M+.", object=DROID, evidence=[0, 1, 1]), None),
    (ask.Claim(text="x", object=DROID, evidence=[0, 1, 5]), "no such evidence entry"),
    (ask.Claim(text="x", object="https://nowhere", evidence=[0]), "row does not exist"),
])
def test_problem(c, reason):
    row = Tools().get_object(c.object)
    got = ask.problem(row, c)
    assert (got is None and c.evidence == [0, 1]) if reason is None else got[0] == reason


def test_search_returns_twenty_short_hits():
    model, seen = script([("search_rows", {"text": "DROID"})], [claim("DROID has 76k successful episodes.")])
    ask.make_agent(model).run_sync("q", deps=Tools())
    hits = seen[1][-1].parts[0].content
    assert len(hits) == ask.SEARCH_HITS and all(len(h["description"]) <= ask.DESCRIPTION_CHARS + 3 for h in hits)


@pytest.mark.parametrize("text, row, reason", [
    ("DROID covers diverse scenes and many tasks.", {}, None),
    ("DROID was collected by teleoperation in many scenes.", {}, "quote does not state the claim"),
    ("DROID was recorded in varied scenes.", {}, "quote does not state the claim"),  # one shared word
    ("Octo is pretrained on DROID scenes.", {"type": "https://kdb.aegean.ai/vla/classes/model"},
     "training claim not on a trained_on row"),
    ("Octo is trained on DROID.", {"type": "https://kdb.aegean.ai/vla/classes/trained-on"}, None),
    ("Octo was trained on diverse scenes and tasks.", {"type": "https://kdb.aegean.ai/vla/classes/model"}, None),  # no dataset
])
def test_relevance_and_training_claims(text, row, reason):
    got = ask.problem(ROW | row, ask.Claim(text=text, object=DROID, evidence=[2]), {"droid", "open x-embodiment"})
    assert (got is None) if reason is None else got[0] == reason
