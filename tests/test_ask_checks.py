"""The ask agent's number check, its retry message and its search cap, with a scripted model: no model calls."""

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import ask

DROID = "https://data.aegean.ai/vla/team-ai-01/datasets/droid"
ROW = {"iri": DROID, "title": "DROID", "description": "x" * 500,
       "evidence": [{"page": 4, "quote": "DROID consists of 76k successful episodes; roughly 16k trajectories were "
                                         "labeled as not successful"},
                    {"page": 9, "quote": "RDT-1B is pre-trained on 1M+ trajectories from 46 datasets"}]}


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


def test_a_number_no_quote_states_is_still_sent_back():
    model, seen = script(*[[claim("DROID has 564 scenes.")]] * 3)
    with pytest.raises(UnexpectedModelBehavior, match="output retries"):
        ask.make_agent(model).run_sync("q", deps=Tools())
    retry = next(p for m in seen[1] for p in m.parts if p.part_kind == "retry-prompt")
    assert "564" in retry.content and "its own claim citing that row" in retry.content


def test_search_returns_twenty_short_hits():
    model, seen = script([("search_rows", {"text": "DROID"})], [claim("DROID has 76k successful episodes.")])
    ask.make_agent(model).run_sync("q", deps=Tools())
    hits = seen[1][-1].parts[0].content
    assert len(hits) == ask.SEARCH_HITS and all(len(h["description"]) <= ask.DESCRIPTION_CHARS + 3 for h in hits)
