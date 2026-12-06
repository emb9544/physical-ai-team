"""π names slug to "pi"; names equal after lowercasing and dropping non-alphanumerics make one row."""

import pytest

from kdbagent.ingest import canonical, compact, merge_same_names, slug

B = "https://data.aegean.ai/vla/team-x/models/"


@pytest.mark.parametrize("name, key", [("π0", "pi0"), ("π0.5", "pi0-5"), ("π0-FAST", "pi0-fast"),
                                       ("π 0.5", "pi-0-5"), ("RT-1", "rt-1")])
def test_pi_becomes_pi(name, key):
    assert slug(name) == key
    assert canonical(name)[0] == key


@pytest.mark.parametrize("a, b", [("GR00T N1", "GR00TN1"), ("Spatial vla", "SpatialVLA"), ("π 0.5", "π0.5"),
                                  ("BridgeData V2", "Bridge data v2"), ("RoboTwin 2.0", "RoboTwin2.0")])
def test_spellings_that_merge(a, b):
    assert compact(a) == compact(b)


@pytest.mark.parametrize("a, b", [("RT-1", "RT-1-X"), ("VLA", "VLAs"), ("RoboTwin 1.0", "RoboTwin 2.0"),
                                  ("π0", "π0.5"), ("OpenVLA", "OpenVLA-OFT")])
def test_different_names_stay_apart(a, b):
    assert compact(a) != compact(b)


def _row(key, title, page=1, aliases=None):
    r = {"iri": B + key, "title": title, "description": "d",
         "evidence": [{"sha256": "s", "page": page, "quote": f"{title} on page {page}"}]}
    if aliases:
        r["aliases"] = aliases
    return r


def test_two_spellings_in_one_paper_make_one_row():
    rows = {B + "gr00t-n1": _row("gr00t-n1", "GR00T N1", 1), B + "gr00tn1": _row("gr00tn1", "GR00TN1", 2)}
    moved = merge_same_names(rows, {})
    assert list(rows) == [B + "gr00t-n1"]  # the longer title keeps its key
    row = rows[B + "gr00t-n1"]
    assert row["iri"] == B + "gr00t-n1" and row["title"] == "GR00T N1" and row["aliases"] == ["GR00TN1"]
    assert [r["page"] for r in row["evidence"]] == [1, 2]
    assert moved == {B + "gr00tn1": B + "gr00t-n1"}


def test_a_spelling_joins_the_row_already_in_the_lake():
    rows = {B + "spatial-vla": _row("spatial-vla", "Spatial vla")}
    moved = merge_same_names(rows, {"spatialvla": B + "spatialvla"})
    assert list(rows) == [B + "spatialvla"] and rows[B + "spatialvla"]["iri"] == B + "spatialvla"
    assert moved == {B + "spatial-vla": B + "spatialvla"}


def test_dataset_collection_terms_are_unioned():
    a, b = _row("bridgedata-v2", "BridgeData V2"), _row("bridge-data-v2", "Bridge data v2", 3)
    a["collection"], b["collection"] = ["teleop"], ["teleop", "human"]
    rows = {a["iri"]: a, b["iri"]: b}
    merge_same_names(rows, {})
    (row,) = rows.values()
    assert row["collection"] == ["teleop", "human"]


def test_nothing_moves_when_no_names_collide():
    rows = {B + "rt-1": _row("rt-1", "RT-1"), B + "rt-1-x": _row("rt-1-x", "RT-1-X")}
    assert merge_same_names(rows, {}) == {} and len(rows) == 2


def test_the_spelling_with_more_evidence_keeps_the_key_and_title():
    a = _row("spatial-vla", "Spatial vla", 1)
    b = _row("spatialvla", "SpatialVLA", 2)
    b["evidence"].append({"sha256": "s", "page": 3, "quote": "SpatialVLA again"})
    rows = {a["iri"]: a, b["iri"]: b}
    merge_same_names(rows, {})
    (row,) = rows.values()
    assert row["iri"] == B + "spatialvla" and row["title"] == "SpatialVLA" and row["aliases"] == ["Spatial vla"]
    assert len(row["evidence"]) == 3


def test_the_spelling_in_the_paper_title_wins_a_tie():
    a, b = _row("spatial-vla", "Spatial vla", 1), _row("spatialvla", "SpatialVLA", 2)
    rows = {a["iri"]: a, b["iri"]: b}
    merge_same_names(rows, {}, "SpatialVLA: Exploring Spatial Representations for Visual-Language-Action Model")
    assert list(rows) == [B + "spatialvla"] and rows[B + "spatialvla"]["title"] == "SpatialVLA"


def test_more_capitals_win_a_tie_outside_the_title():
    a, b = _row("spatial-vla", "Spatial vla", 16), _row("spatialvla", "SpatialVLA", 7)
    rows = {a["iri"]: a, b["iri"]: b}
    merge_same_names(rows, {}, "NORA: A Small Open-Sourced Generalist Vision Language Action Model")
    assert list(rows) == [B + "spatialvla"] and rows[B + "spatialvla"]["aliases"] == ["Spatial vla"]
