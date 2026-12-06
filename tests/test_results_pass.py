"""The results pass: page choice, the checks a result must pass, and ingest reading its cache. No model calls."""

import json
import sys
from pathlib import Path

import pdfplumber
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import results_pass as R  # noqa: E402
from kdb_tools.agent import Chunk  # noqa: E402
from kdbagent import ingest as I  # noqa: E402

OFT = ROOT / "kdb" / "papers" / "2502.19645.pdf"
ROBOVLMS = ROOT / "kdb" / "papers" / "2412.14058.pdf"
SENT = ("In LIBERO, OpenVLA-OFT establishes a new state of the art by achieving 97.1% average success rate "
        "across four task suites, outperforming both fine-tuned OpenVLA")
ROW = "OpenVLA-OFT(OpenVLA(fine-tuned)+PD&AC,Cont-L1)(ours) 96.2 98.3 96.2 90.7 95.3"


def need(pdf):
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")


def test_oft_pages_name_libero_and_skip_the_reference_list():
    need(OFT)
    sel = R.select_pages(OFT)
    pages = [s["page"] for s in sel]
    assert 6 in pages and all(s["kind"] != "references" for s in sel)
    assert R.chunks_of([5, 6, 7, 10]) == [[5, 6], [7], [10]]


def test_a_run_together_appendix_heading_ends_the_reference_list():
    need(ROBOVLMS)
    with pdfplumber.open(ROBOVLMS) as pdf:
        kinds = R.page_kinds(pdf)
    assert kinds[24] == "references" and kinds[26] == "appendix" and kinds[29] == "appendix"


def _fact(**kw):
    base = dict(quote=ROW, page=6, entity="OpenVLA-OFT", value=96.2, metric="success rate (%)", benchmark="libero",
                suite="libero-spatial", task="manipulation", embodiment="franka-panda")
    return R.ResultFact(**(base | kw))


@pytest.mark.parametrize("kw, why", [
    ({}, "a table row does not count"),
    ({"quote": SENT, "value": 97.1, "suite": "libero", "page": 1}, None),
    ({"value": 97.1}, "does not appear in the quote"),
    ({"embodiment": "widowx-250"}, "is not a robot of libero"),
    ({"suite": "calvin"}, "does not belong to benchmark"),
    ({"entity": "Octo"}, "is not one of this paper's models"),
    ({"page": 7}, "not one of the pages"),
    ({"quote": "OpenVLA-OFT scores 96.2 on every suite."}, "is not a sentence on that page"),
])
def test_checks_on_a_result(kw, why):
    need(OFT)
    with pdfplumber.open(OFT) as pdf:
        got = R.problems(_fact(**kw), Chunk(OFT, [1, 5, 6]), pdf, {"openvlaoft": "OpenVLA-OFT", "openvla": "OpenVLA"})
    assert (not got) if why is None else any(why in p for p in got), got


def test_ingest_reads_the_results_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "facts-cache").mkdir()
    fact = R.as_fact(_fact(entity="openvlaoft").model_dump(), {"openvlaoft": "OpenVLA-OFT"})
    (tmp_path / "facts-cache" / "2502.19645.results.json").write_text(json.dumps([fact]))
    got = I.results_facts(I.Paper(Path("2502.19645.pdf"), "sha"))
    assert len(got) == 1 and got[0].kind == "result" and got[0].entity == "OpenVLA-OFT"
    assert I.results_facts(I.Paper(Path("1111.11111.pdf"), "sha")) == []


@pytest.mark.parametrize("entity, value, quote, own, why", [
    ("UniVLA", 56.5, "UniVLA achieves 56.5% success rate, surpassing CLOVER (45.4%) by 11.1%.", {"univla"}, None),
    ("CogACT", 51.3, "Our model also attains the highest average success rate of 51.3%.", {"cogact"}, None),
    ("SpatialVLA", 76.5, "OpenVLA achieves the best average (76.5%).", {"nora"}, "does not name"),
    ("Octo", 51.3, "Our model attains 51.3%.", {"cogact"}, "does not name"),
    ("UniVLA", 11.1, "UniVLA surpasses CLOVER by 11.1%.", {"univla"}, "is a change"),
    ("UniVLA", 18.5, "UniVLA gets an 18.5% increase in success rate.", {"univla"}, "is a change"),
    ("SimpleVLA-RL", 15.0, "SimpleVLA-RL achieves 5%-15% improvements.", {"simplevlarl"}, "is a change"),
    ("OpenVLA-OFT_m+PT", 79.6, "AsshowninTable2,ourmethodachievesthehighestoverallsuccessrate(79.6%),outperformingall",
     {"openvlaoftmpt"}, None),
    ("OpenVLA-OFT_m+PT", 79.6, "Four baselines reach 79.6%.", {"openvlaoftmpt"}, "does not name"),
])
def test_attribution(entity, value, quote, own, why):
    got = R.attribution(entity, value, quote, own)
    assert (not got) if why is None else any(why in p for p in got), got
