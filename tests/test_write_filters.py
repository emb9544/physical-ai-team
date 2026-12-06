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
from kdbagent.ingest import _is_appendix_heading, in_references, references_start, top_down

PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"


def _refs(arxiv_id):
    pdf = PAPERS / f"{arxiv_id}.pdf"
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")
    return pdfplumber.open(pdf)


def _inside(pdf, refs, page, quote):
    return in_references(refs, page, top_down(find_quote(pdf.pages[page - 1], quote)[0], pdf.pages[page - 1].height))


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


class _Page:
    """A stand-in for a pdfplumber page: one word per line, at the given heights."""
    width = 600

    def __init__(self, lines):
        self.lines = lines

    def extract_words(self, **_):
        return [{"text": t, "top": top, "x0": 60} for top, t in self.lines]


class _Pdf:
    def __init__(self, pages):
        self.pages = [_Page(p) for p in pages]


def test_no_references_heading_means_no_filtering():
    pdf = _Pdf([[(80, "Title")], [(80, "Method")], [(80, "Conclusion")]])
    refs = references_start(pdf)
    assert refs is None
    assert not any(in_references(refs, p, (60, 100, 500, 120)) for p in (1, 2, 3))


def test_pages_before_the_references_and_the_appendix_after_them_are_kept():
    pdf = _Pdf([[(80, "Title")], [(80, "Appendix")], [(400, "References")], [(80, "Smith")],
                [(80, "APPENDIX"), (120, "Details")]])
    refs = references_start(pdf)
    assert refs[0] == 3 and refs[4][0] == 5
    assert not in_references(refs, 2, (60, 100, 500, 120))  # an appendix page before the references
    assert not in_references(refs, 3, (60, 100, 500, 120))  # body text above the heading
    assert in_references(refs, 3, (60, 420, 500, 440))
    assert in_references(refs, 4, (60, 100, 500, 120))
    assert not in_references(refs, 5, (60, 130, 500, 150))  # the appendix after the references


@pytest.mark.parametrize("text, yes", [("APPENDIXA", True), ("APPENDIX A", True), ("Appendix B", True),
                                       ("APPENDIXD", True), ("APPENDIX", True), ("APPENDIXES OF X, 2020.", False),
                                       ("Appendixes", False)])
def test_run_together_appendix_headings(text, yes):
    assert _is_appendix_heading(text) is yes


def test_robovlms_reference_list_ends_at_appendix_a():
    pdf_path = Path(__file__).resolve().parents[1] / "kdb" / "papers" / "2412.14058.pdf"
    if not pdf_path.exists():
        pytest.skip("RoboVLMs PDF is not here")
    with pdfplumber.open(pdf_path) as pdf:
        refs = references_start(pdf)
    assert refs[0] == 23 and refs[4][0] == 26


def test_text_above_the_references_heading_on_its_page_is_kept():
    """find_quote measures from the bottom; the heading from the top. RDT's ethics statement (p11) sits above it."""
    pdf_path = PAPERS / "2410.07864.pdf"
    if not pdf_path.exists():
        pytest.skip("RDT PDF is not here")
    with pdfplumber.open(pdf_path) as pdf:
        refs = references_start(pdf)
        page = pdf.pages[10]
        box = find_quote(page, "Our finetuning dataset is collected by the authors of this paper along with some volunteers.")[0]
        assert refs[0] == 11 and not in_references(refs, 11, top_down(box, page.height))
