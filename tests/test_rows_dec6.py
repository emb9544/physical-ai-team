"""Result row ids, the benchmark/robot fit, the one-off fact drop, and the reviewed dataset seed."""

import json
from pathlib import Path

import pytest

from kdbagent import ingest as I
from kdbagent import training as T

PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"


def test_two_numbers_in_one_quote_get_two_ids():
    q = "Our model achieves 74.8% in Visual Matching and 61.3% in Variant Aggregation."
    assert I.result_tag(q, 74.8) != I.result_tag(q, 61.3)
    assert I.result_tag(q, 74.8) == I.result_tag(q, 74.8)


@pytest.mark.parametrize("benchmark, robot, fits", [
    ("libero", "franka-panda", True), ("libero-long", "franka-panda", True), ("libero", "google-robot", False),
    ("libero", "widowx-250", False), ("calvin", "franka-panda", True), ("calvin", "aloha", False),
    ("simpler", "google-robot", True), ("simpler", "widowx-250", True), ("simpler", "franka-panda", False),
    (None, "aloha", True),
])
def test_robot_fits_benchmark(benchmark, robot, fits):
    assert I.robot_fits(benchmark, robot) is fits


def test_the_cot_vla_line_is_dropped_as_openvla_evidence():
    assert ("2503.22020", 6, "We evaluate our approach against four state-of-the-art baselines.") in I.DROP_FACTS


def test_every_seed_row_is_verbatim_and_has_terms():
    rows = json.loads(T.SEED.read_text())
    assert len(rows) == 17
    names = {r["dataset"] for r in rows}
    assert {"LIBERO", "DROID", "RT-1 robot dataset"} <= names and not names & {"Ego4D", "WebLI"}
    for paper in sorted({r["paper"] for r in rows}):
        pdf = PAPERS / f"{paper}.pdf"
        if not pdf.exists():
            pytest.skip(f"{pdf} is not here")
        got = T.seed_datasets(pdf)
        assert got and all(f.kind == "dataset" and f.collection for f in got)


def test_seed_names_meet_the_link_keys():
    keys = {I.compact(I.canonical(r["dataset"])[0]) for r in json.loads(T.SEED.read_text())}
    for link in ("libero", "rt-1-robot", "droid", "gr00t-n1-humanoid-pre-training", "smolvla-community-datasets"):
        assert I.compact(link) in keys


def test_a_seed_quote_not_on_its_page_fails_loudly(tmp_path):
    pdf = PAPERS / "2306.03310.pdf"
    if not pdf.exists():
        pytest.skip("LIBERO PDF is not here")
    bad = tmp_path / "seed.json"
    bad.write_text(json.dumps([{"paper": "2306.03310", "dataset": "LIBERO", "page": 2,
                                "collection": ["teleoperation"], "quote": "LIBERO was collected by robots alone."}]))
    with pytest.raises(T.ManualQuoteError, match="not verbatim"):
        T.seed_datasets(pdf, bad)


def test_a_seed_never_touches_a_dataset_that_has_a_row(monkeypatch):
    seeds = [I.Fact(quote="q", page=1, entity="LIBERO", kind="dataset", sentence="s", collection=["teleoperation"]),
             I.Fact(quote="q", page=1, entity="DROID", kind="dataset", sentence="s", collection=["teleoperation"])]
    monkeypatch.setattr(T, "seed_datasets", lambda pdf: seeds)
    monkeypatch.setattr(I, "KdbTools", lambda root, ctx=None: None)
    monkeypatch.setattr(I, "lake_keys", lambda tools, kind: {"libero": "https://x/datasets/libero"})

    class Ctx:
        root = Path(".")

    got = I.seed_facts(Ctx(), I.Paper(Path("2403.12945.pdf"), "sha"), [])
    assert [f.entity for f in got] == ["DROID"]


def test_droid_is_not_a_model():
    import json as _json
    cache = Path(__file__).resolve().parents[1] / "facts-cache" / "2403.12945.json"
    if not cache.exists():
        pytest.skip("no DROID cache here")
    model_quotes = {(f["page"], f["quote"]) for f in _json.loads(cache.read_text())
                    if f["kind"] == "model" and f["entity"] == "DROID"}
    assert model_quotes and all(("2403.12945", p, q) in I.DROP_FACTS for p, q in model_quotes)


@pytest.mark.parametrize("kind, name, junk", [
    ("model", "Vision-Language-Action models", True), ("model", "Vision-Language-Action (VLA) models", True),
    ("model", "vision-language-action", True), ("model", "VLAs", True), ("model", "models", True),
    ("dataset", "VLA", True), ("model", "LIBERO-Plus", True), ("model", "SIMPLER", True), ("model", "CALVIN", True),
    ("dataset", "LIBERO", False), ("dataset", "CALVIN", False), ("model", "OpenVLA", False),
    ("model", "OpenVLA-OFT_m", False), ("model", "VLA-Adapter", False), ("model", "π0", False),
    ("result", "models", False),
])
def test_categories_and_benchmarks_are_not_entities(kind, name, junk):
    assert I.junk_entity(kind, name, I.benchmark_names(PAPERS.parent)) is junk


def test_an_entity_drop_keeps_the_seed_on_the_same_sentence():
    q = ("Leveraging our highly automated generalization pipeline, we constructed an extensive training "
         "dataset comprising over 20,000 successful trajectories.")
    keys = lambda entity: {("2510.13626", 8, q), ("2510.13626", 8, q, entity)}  # noqa: E731
    assert keys("LIBERO") & I.DROP_FACTS and not keys("LIBERO-Plus generalized training dataset") & I.DROP_FACTS
