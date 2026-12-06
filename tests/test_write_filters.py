"""write_rows filters: a trained_on link needs a quote that names the dataset."""

from kdbagent.ingest import quote_names


def test_a_link_needs_the_dataset_named_in_its_quote():
    oft = ("Our Optimized Fine-Tuning (OFT) recipe enhances fine-tuned OpenVLA policies through improved "
           "inference efficiency, model quality, and input-output flexibility.")
    assert not quote_names(oft, "Open X-Embodiment")
    assert not quote_names("we collect 20-80 trajectories to finetune our model.", "N/A")
    assert quote_names("fine-tuned on 970k trajectories from the Open-X Embodiment [1] dataset.", "Open X-Embodiment")
    assert quote_names("cross-embodiment data from OpenX and human videos.", "Open X-Embodiment")
    assert quote_names("Bridge-V2 data is included in our pretraining dataset.", "BridgeData V2")
    assert quote_names("We pretrain on the GNM dataset.", "GNM")
    assert not quote_names("We pretrain on GNMX.", "GNM")


# --- reference-list filter -------------------------------------------------------------------------------------

from pathlib import Path

import pdfplumber
import pytest

from kdb_tools.locate import find_quote
from kdbagent.ingest import _is_appendix_heading, in_references, references_start

PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"


def _refs(arxiv_id):
    pdf = PAPERS / f"{arxiv_id}.pdf"
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")
    return pdfplumber.open(pdf)


def _inside(pdf, refs, page, quote):
    return in_references(refs, page, find_quote(pdf.pages[page - 1], quote)[0])


def test_reference_entries_are_inside_and_appendix_and_body_are_outside():
    with _refs("2406.09246") as pdf:  # OpenVLA: references p12, appendix from p21
        refs = references_start(pdf)
        assert refs[0] == 12 and refs[4][0] == 21
        assert _inside(pdf, refs, 16, "Learning to grasp from 50k tries and 700 robot hours.")
        assert _inside(pdf, refs, 16, "A crowdsourcing platform for robotic skill learning through imitation.")
        assert not _inside(pdf, refs, 5, "The full OpenX dataset, at the time of writing, consists of more than 70 "
                                         "individual robot datasets")


def test_two_columns_left_body_stays_when_references_start_on_the_right():
    with _refs("2303.04137") as pdf:  # Diffusion Policy: 'References' heads the right column of p13
        refs = references_start(pdf)
        assert refs[:1] == (13,) and refs[2] > refs[3] / 2
        assert not in_references(refs, 13, (51, 707, 292, 760))  # left column below the heading: Limitations
        assert in_references(refs, 13, (304, 719, 544, 760))
        assert not in_references(refs, 16, (51, 140, 292, 160))  # Appendix A


@pytest.mark.parametrize("text, ok", [
    ("APPENDIX", True), ("A. Contributions", True), ("A Diffusion Policy Implementation Details", True),
    ("E. Baseline Methods Hyperparameters and Training Details", True),
    ("C. Finn and S. Levine. Deep visual foresight for planning", False),
    ("C.Finn. Robonet: Large-scalemulti-robotlearning.", False),
    ("D. Metzler. Ul2: Unifying language learning", False),
    ("A survey. arXiv preprint arXiv:2312.10807, 2023.", False),
])
def test_appendix_headings(text, ok):
    assert _is_appendix_heading(text) == ok
