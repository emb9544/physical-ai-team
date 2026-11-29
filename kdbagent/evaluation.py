
from dataclasses import dataclass

from kdb_tools.agent import problems_with
from kdbagent.ingest import Fact


@dataclass
class FactReview:
    entity: str
    page: int
    quote_on_page: bool
    sentence_format_ok: bool


def sentence_format_ok(quote: str) -> bool:
    """Check whether a quote looks like a complete sentence."""

    quote = quote.strip()

    if not quote:
        return False

    starts_correctly = quote[0].isupper()
    ends_correctly = quote.endswith((".", "!", "?"))

    return starts_correctly and ends_correctly


def evaluate_facts(chunk, facts: list[Fact]) -> list[FactReview]:
    """Evaluate the evidence for each extracted fact."""

    reviews = []

    for fact in facts:
        problems = problems_with(chunk, [fact])

        review = FactReview(
            entity=fact.entity,
            page=fact.page,
            quote_on_page=(len(problems) == 0),
            sentence_format_ok=sentence_format_ok(fact.quote),
        )

        reviews.append(review)

    return reviews
