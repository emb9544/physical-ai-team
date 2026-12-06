"""paper_title skips logo letters and drop caps; ingest() never writes a full cache that hides a skipped chunk."""

import json
from pathlib import Path

import pytest

from kdbagent import ingest as I
from kdbagent.ingest import ChunkFacts, Fact, Paper

PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"


@pytest.mark.parametrize("arxiv_id, title", [
    ("2310.08864", "Open X-Embodiment: Robotic Learning Datasets and RT-X Models"),
    ("2303.04137", "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"),
    ("2503.22020", "CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action"),
])
def test_paper_title_skips_a_big_single_letter(arxiv_id, title):
    pdf = PAPERS / f"{arxiv_id}.pdf"
    if not pdf.exists():
        pytest.skip(f"{pdf} is not here")
    assert I.paper_title(pdf).startswith(title)


def _fact(page):
    return Fact(quote=f"quote on page {page}.", page=page, entity=f"Model{page}", kind="model",
                sentence="s")


def _setup(monkeypatch, tmp_path, fail_pages):
    monkeypatch.chdir(tmp_path)
    pdf = tmp_path / "1234.56789.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    chunks = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    monkeypatch.setattr(I, "register", lambda ctx, p, origin=None: Paper(pdf, "sha"))
    monkeypatch.setattr(I, "pdf_chunks", lambda p, n: iter((I.Chunk(pdf, c), f"pages {c}") for c in chunks))
    monkeypatch.setattr(I.guard, "check", lambda prompt, context: None)

    def extract(agent, p, pages, prompt):
        calls.append(pages)
        return None if pages in fail_pages else ChunkFacts(facts=[_fact(pages[0])])

    monkeypatch.setattr(I, "extract", extract)
    written = []
    monkeypatch.setattr(I, "write_rows", lambda ctx, paper, facts: written.append(facts) or [])
    monkeypatch.setattr(I, "check", lambda ctx, rows: I.Checked())
    return calls, written


def test_a_skipped_chunk_blocks_the_full_cache_and_a_rerun_retries_only_it(monkeypatch, tmp_path):
    calls, written = _setup(monkeypatch, tmp_path, fail_pages=[[4, 5, 6]])
    I.ingest(None, Path("1234.56789.pdf"), agent=None, context=32768)
    part = tmp_path / "facts-cache" / "1234.56789"
    assert sorted(f.name for f in part.iterdir()) == ["1.json", "7.json"]
    assert not (tmp_path / "facts-cache" / "1234.56789.json").exists()
    assert calls == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]

    calls2, written2 = _setup(monkeypatch, tmp_path, fail_pages=[])
    I.ingest(None, Path("1234.56789.pdf"), agent=None, context=32768)
    assert calls2 == [[4, 5, 6]]  # only the missing chunk goes to the model
    full = json.loads((tmp_path / "facts-cache" / "1234.56789.json").read_text())
    assert sorted(f["page"] for f in full) == [1, 4, 7]


def test_no_skipped_chunk_writes_the_full_cache(monkeypatch, tmp_path):
    calls, written = _setup(monkeypatch, tmp_path, fail_pages=[])
    I.ingest(None, Path("1234.56789.pdf"), agent=None, context=32768)
    assert (tmp_path / "facts-cache" / "1234.56789.json").exists()
    assert len(written[0]) == 3


def test_title_override_comes_first_even_without_a_pdf(tmp_path):
    for stem, title in I.TITLE_OVERRIDE.items():
        assert I.paper_title(tmp_path / f"{stem}.pdf") == title  # the file does not exist: never opened


def test_no_two_papers_share_a_title():
    titles = {pdf.stem: I.paper_title(pdf) for pdf in sorted(PAPERS.glob("*.pdf"))}
    titles.update({stem: t for stem, t in I.TITLE_OVERRIDE.items() if stem not in titles})
    if len(titles) < 2:
        pytest.skip("no papers here")
    assert all(titles.values()), [s for s, t in titles.items() if not t]
    seen: dict[str, str] = {}
    for stem, t in titles.items():
        key = " ".join(t.lower().split())
        assert key not in seen, f"{stem} and {seen[key]} share the title {t!r}"
        seen[key] = stem
