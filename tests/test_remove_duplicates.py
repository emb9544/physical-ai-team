
from pydantic import BaseModel
from kdbagent.ingest import remove_duplicate_facts


class SampleFact(BaseModel):
    entity: str
    sentence: str


def test_remove_duplicates():
    fact1 = SampleFact(
        entity="Octo",
        sentence="Octo is a robotics model."
    )

    fact2 = SampleFact(
        entity="OpenVLA",
        sentence="OpenVLA is a robotics model."
    )

    fact3 = SampleFact(
        entity="Octo",
        sentence="Octo is a robotics model."
    )

    result = remove_duplicate_facts([fact1, fact2, fact3])

    assert len(result) == 2
    assert result[0].entity == "Octo"
    assert result[1].entity == "OpenVLA"
