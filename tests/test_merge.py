"""merge_existing: a later paper never replaces what an earlier paper wrote on a shared row."""

import json

from kdbagent.ingest import add_ref, merge_existing

A = {"sha256": "aaa", "page": 1, "bbox": [0, 0, 1, 1], "quote": "RT-1 is a Transformer."}
B = {"sha256": "bbb", "page": 3, "bbox": [0, 0, 1, 1], "quote": "We compare against RT-1."}


def test_old_refs_first_new_appended_title_and_description_kept():
    old = {"iri": "m/rt-1", "title": "Robotics Transformer", "aliases": ["RT-1"], "description": "from paper A",
           "evidence": json.dumps([A])}
    new = {"iri": "m/rt-1", "title": "RT-1 model", "description": "from paper B", "evidence": [B],
           "aliases": ["RT1"]}
    merge_existing(old, new)
    assert new["evidence"] == [A, B]  # index 0 still names paper A's statement
    assert new["title"] == "Robotics Transformer" and new["description"] == "from paper A"
    assert new["aliases"] == ["RT-1", "RT-1 model", "RT1"]


def test_merging_the_same_paper_again_changes_nothing():
    old = {"iri": "d/x", "title": "X", "description": "d", "evidence": [A, B], "collection": ["c1"]}
    new = {"iri": "d/x", "title": "X", "description": "d", "evidence": [B, A], "collection": ["c1"]}
    merge_existing(old, new, ("collection",))
    assert new["evidence"] == [A, B] and new["collection"] == ["c1"] and "aliases" not in new


def test_list_columns_are_unioned_old_first():
    old = {"iri": "d/x", "title": "X", "evidence": [A], "collection": ["c1"]}
    new = {"iri": "d/x", "title": "X", "evidence": [], "collection": ["c2", "c1"]}
    merge_existing(old, new, ("collection",))
    assert new["collection"] == ["c1", "c2"]


def test_no_row_in_the_lake_leaves_the_new_row_alone():
    new = {"iri": "m/y", "title": "Y", "evidence": [A]}
    merge_existing(None, new)
    assert new == {"iri": "m/y", "title": "Y", "evidence": [A]}


def test_same_quote_from_another_paper_is_a_different_ref():
    row = {"evidence": [A]}
    assert add_ref(row, {**A, "sha256": "zzz"})
    assert not add_ref(row, dict(A))
    assert len(row["evidence"]) == 2
