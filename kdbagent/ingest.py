"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, Quote, extraction_agent, pdf_chunks
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from kdb_tools.annotate import highlight
from pydantic import BaseModel, Field
from pydantic_ai import Agent
import json
import re
import time
import hashlib
import pdfplumber
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.locate import find_quote
from pydantic_ai.usage import UsageLimits


CLASS = {
    "paper": "https://kdb.aegean.ai/vla/classes/paper",
    "model": "https://kdb.aegean.ai/vla/classes/model",
    "dataset": "https://kdb.aegean.ai/vla/classes/dataset",
    "trained_on": "https://kdb.aegean.ai/vla/classes/trained-on",
    "result": "https://kdb.aegean.ai/vla/classes/result",
    
}

COLLECTION = {
    "human-collected": "https://kdb.aegean.ai/datasets/collection/human-collected",
    "pooled": "https://kdb.aegean.ai/datasets/collection/pooled",
    "programmatically-generated": "https://kdb.aegean.ai/datasets/collection/programmatically-generated",
    "simulated": "https://kdb.aegean.ai/datasets/collection/simulated",
    "cross-embodiment-pooling": "https://kdb.aegean.ai/vla-datasets/collection/cross-embodiment-pooling",
    "scripted-policy": "https://kdb.aegean.ai/vla-datasets/collection/scripted-policy",
    "simulated-teleoperation": "https://kdb.aegean.ai/vla-datasets/collection/simulated-teleoperation",
    "teleoperation": "https://kdb.aegean.ai/vla-datasets/collection/teleoperation",
}

ROLE = {
    "pretraining": "https://kdb.aegean.ai/datasets/roles/pretraining",
    "fine-tuning": "https://kdb.aegean.ai/datasets/roles/fine-tuning",
    "co-training": "https://kdb.aegean.ai/datasets/roles/co-training",
    "cross-embodiment-pretraining": "https://kdb.aegean.ai/vla-datasets/roles/cross-embodiment-pretraining",
    "lora-fine-tuning": "https://kdb.aegean.ai/vla-datasets/roles/lora-fine-tuning",
    "web-data-co-fine-tuning": "https://kdb.aegean.ai/vla-datasets/roles/web-data-co-fine-tuning",
}

R = "https://kdb.aegean.ai/robotics/"
TASK = {k: f"{R}tasks/{k}" for k in ["articulated-object-manipulation", "folding", "long-horizon-manipulation",
        "manipulation", "pick-and-place", "pushing", "stacking", "sweeping"]}
BENCHMARK = {k: f"{R}benchmarks/{k}" for k in ["calvin", "libero-90", "libero-goal", "libero-long",
             "libero-object", "libero-plus", "libero-spatial", "libero", "simpler"]}
EMBODIMENT = {k: f"{R}embodiments/{k}" for k in ["aloha", "franka-panda", "google-robot", "widowx-250"]}
PERTURBATION = {k: f"{R}perturbations/{k}" for k in ["background-texture", "camera-viewpoint",
                "language-instruction", "light-conditions", "object-layout", "perturbation",
                "robot-initial-state", "sensor-noise"]}
TaskName = Literal["articulated-object-manipulation", "folding", "long-horizon-manipulation", "manipulation",
                   "pick-and-place", "pushing", "stacking", "sweeping"]
BenchmarkName = Literal["calvin", "libero-90", "libero-goal", "libero-long", "libero-object", "libero-plus",
                        "libero-spatial", "libero", "simpler"]
EmbodimentName = Literal["aloha", "franka-panda", "google-robot", "widowx-250"]
PerturbationName = Literal["background-texture", "camera-viewpoint", "language-instruction", "light-conditions",
                           "object-layout", "perturbation", "robot-initial-state", "sensor-noise"]

class Fact(Quote):
    entity: str = Field(description="the model, dataset or benchmark the sentence is about, named as the paper names it")
    kind: Literal["model", "dataset", "benchmark", "result"]
    sentence: str = Field(description="one sentence in your own words that the quote supports")
    collection: list[Literal["human-collected", "pooled", "programmatically-generated", "simulated",
                             "cross-embodiment-pooling", "scripted-policy", "simulated-teleoperation",
                             "teleoperation"]] = Field(
        default_factory=list,
        description="for a dataset fact only: how the data was collected, chosen only if this quote says so; "
                    "otherwise leave it empty")
    trained_on: str | None = Field(
        default=None,
        description="for a model fact only: the dataset this quote says the model was trained on, named as the "
                    "paper names it; otherwise leave empty")
    role: Literal["pretraining", "fine-tuning", "co-training", "cross-embodiment-pretraining",
                  "lora-fine-tuning", "web-data-co-fine-tuning"] | None = Field(
        default=None, description="how the model uses that dataset; set only together with trained_on") 
    value: float | None = Field(default=None, description="for a result fact only: the number the quote reports")
    metric: str | None = Field(default=None, description="for a result fact only: what the number measures, such as 'success rate (%)'")
    task: TaskName | None = Field(default=None, description="the task, only if this quote states it")
    benchmark: BenchmarkName | None = Field(default=None, description="for a result fact only: the benchmark")
    suite: BenchmarkName | None = Field(default=None, description="for a result fact only: the suite of the benchmark, if any")
    embodiment: EmbodimentName | None = Field(default=None, description="the robot, only if this quote names it; any fact kind may carry it")    
    perturbation: PerturbationName | None = Field(default=None, description="for a result fact only: the perturbation applied, if any")
    trials: int | None = Field(default=None, description="for a result fact only: the number of trials, only if stated")   
    


class ChunkFacts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)



INSTRUCTIONS = (
    "You are a research assistant analyzing scientific papers "
    "about vision-language-action (VLA) robotics models. "

    "Your goal is to extract accurate facts about models, "
    "datasets, and benchmarks mentioned in the paper. "

    "For each fact, identify the entity name exactly as the "
    "paper names it. Classify the entity as model, dataset, "
    "or benchmark. "

    "Write one short sentence explaining the fact in your "
    "own words. Include one exact supporting sentence "
    "copied from the provided PDF page. "

    "Only extract facts supported by the provided pages. "
    "Do not invent model names, datasets, results, "
    "or supporting evidence. "

    "Do not confuse training datasets with evaluation "
    "benchmarks. If the evidence is unclear, skip the fact. "
    "Avoid repeating identical facts. "
    "Never take a quote from the reference list, the acknowledgments, "
    "a figure caption or a table caption."
    " For a model fact, if the quote says which dataset the model was trained on, fill trained_on and role; "
    "otherwise leave both empty."
    " A result fact has kind 'result', the model's name as entity, and a quote that states the number. Fill "
    "value, metric, task, benchmark and embodiment only from terms the page supports; if it does not state them, "
    "do not make a result fact. Fill trials only if the paper says how many."
    " Separately, whenever the paper names the robot it uses or evaluates on (for example a Franka Emika Panda "
    "arm or a WidowX), emit one fact for that sentence with kind 'benchmark', the benchmark or system as entity, "
    "and embodiment filled. Do the same for the task type if one sentence states it."
)



@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    """The chunk agent. Given the kDB root, it can also call find_quote, find_value, find_cell and check_pages
    from kdb-tools, so it can look a quote up before it answers instead of being sent back."""
    return extraction_agent(model, ChunkFacts, INSTRUCTIONS, root=root, settings=settings, retries=6)


def extract(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str) -> ChunkFacts | None:
    for wait in (20, 45, 90, None):
        try:
            return agent.run_sync(prompt, deps=Chunk(pdf, pages),
                                  usage_limits=UsageLimits(request_limit=150)).output
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            if "request_limit" in low or ("retries" in low and ("exceeded" in low or "maximum" in low)):
                print(f"skipping pages {pages}: the model could not give checkable evidence")
                return None
            if wait is None or not ("429" in msg or "finish_reason" in msg or "Invalid response" in msg):
                raise
            print(f"transient model error, waiting {wait}s: {msg[:80]}")
            time.sleep(wait)



def remove_duplicate_facts(facts: list[Fact]) -> list[Fact]:
    unique_facts = []
    seen = set()

    for fact in facts:
        fact_key = fact.model_dump_json()

        if fact_key not in seen:
            seen.add(fact_key)
            unique_facts.append(fact)

    return unique_facts



def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int, pages_per_chunk: int = 3,
           origin: str | None = None) -> Ingested:
    paper = register(ctx, pdf, origin)
    cache = Path("facts-cache") / f"{paper.arxiv_id}.json"
    if cache.exists():
        facts = [Fact.model_validate(x) for x in json.loads(cache.read_text())]
    else:
        facts: list[Fact] = []
        part = Path("facts-cache") / paper.arxiv_id
        part.mkdir(parents=True, exist_ok=True)
        skipped: list[list[int]] = []
        for chunk, prompt in pdf_chunks(paper.pdf, pages_per_chunk):
            f = part / f"{chunk.pages[0]}.json"
            if f.exists():
                got = [Fact.model_validate(x) for x in json.loads(f.read_text())]
            else:
                guard.check(prompt, context)
                res = extract(agent, paper.pdf, chunk.pages, prompt)
                if res is None:
                    skipped.append(chunk.pages)
                    continue  # skipped chunk: not cached, so a rerun tries it again
                got = res.facts
                f.write_text(json.dumps([x.model_dump() for x in got]))
            facts = remove_duplicate_facts(facts + got)
        if skipped:
            # No full cache: it would be read next time instead of the chunks, so the missing ones would never be
            # retried. The per-chunk files stay, and a rerun asks the model only for the skipped pages.
            print(f"not writing {cache}: {len(skipped)} chunk(s) skipped, pages {skipped}; rerun to retry them")
        else:
            cache.write_text(json.dumps([x.model_dump() for x in facts]))
    extra, reviewed = training_facts(paper)
    extra += results_facts(paper) + seed_facts(ctx, paper, facts) + manual_evidence(paper)
    # reviewed only when there are reviewed links, so a write_rows with the starter's three arguments still works
    rows = write_rows(ctx, paper, facts + extra, reviewed=reviewed) if reviewed else write_rows(ctx, paper, facts + extra)
    return Ingested(paper, facts + extra, rows, check(ctx, rows))


def training_facts(paper: Paper) -> tuple[list[Fact], set[tuple[str, str]]]:
    """The finder's facts (facts-cache/<id>.training.json) plus the hand-reviewed links for this paper, and the
    (quote, dataset) keys of the reviewed ones, which skip the quote-names-the-dataset check."""
    from .training import as_facts, manual_facts
    found = as_facts(Path("facts-cache") / f"{paper.arxiv_id}.training.json")
    manual = manual_facts(paper.pdf)  # raises if a reviewed quote is not verbatim on its page
    if found or manual:
        print(f"{len(found)} facts from the training pass, {len(manual)} reviewed links")
    return found + manual, {(f.quote, f.trained_on) for f in manual}


def seed_facts(ctx: Context, paper: Paper, facts: list[Fact]) -> list[Fact]:
    """The reviewed dataset rows for this paper (scripts/dataset_seed.json) as dataset facts, so links to them
    resolve. A seed never changes a dataset that already has a row (in the lake, or from this paper's own facts
    with a collection); its spelling joins the row's key by the compact rule."""
    from .training import seed_datasets
    seeds = seed_datasets(paper.pdf)  # raises if a quote is not verbatim on its page
    if not seeds:
        return []
    have = set(lake_keys(KdbTools(ctx.root, ctx=ctx), "dataset"))
    have |= {compact(canonical(f.entity)[0]) for f in facts if f.kind == "dataset" and f.collection}
    keep = [f for f in seeds if compact(canonical(f.entity)[0]) not in have]
    for f in seeds:
        if f not in keep:
            print(f"seed dataset {f.entity}: a row already exists; left as it is")
    if keep:
        print(f"{len(keep)} dataset rows from the seed: {', '.join(f.entity for f in keep)}")
    return keep


def results_facts(paper: Paper) -> list[Fact]:
    """The results pass's facts (facts-cache/<id>.results.json, from scripts/results_pass.py), as result facts that
    write_rows checks like any other: quote on its page, a model row, ontology Terms."""
    path = Path("facts-cache") / f"{paper.arxiv_id}.results.json"
    found = [Fact.model_validate(x) for x in json.loads(path.read_text())] if path.exists() else []
    found = [f.model_copy(update=RESULT_FIXES.get((paper.arxiv_id, f.page, f.quote), {})) for f in found]
    if found:
        print(f"{len(found)} facts from the results pass")
    return found


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()

def _pi(name: str) -> str:
    return name.replace("π", "pi").replace("Π", "pi")  # π0 -> pi0, not "0"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _pi(name).lower()).strip("-")


def compact(name: str) -> str:
    """The name lowercased with every non-alphanumeric removed: two names equal here are one entity
    (GR00T N1 = GR00TN1, Spatial vla = SpatialVLA, π0.5 = π 0.5)."""
    return re.sub(r"[^a-z0-9]", "", _pi(name).lower())

TABLE = {"paper": "papers", "model": "models", "dataset": "datasets", "trained_on": "trained_on", "result": "results"}


# Spellings of one dataset that slug to different keys: all map to one key, so one row.
SAME_KEY = {k: "open-x-embodiment" for k in
            ("openx", "open-x", "oxe", "openx-embodiment", "open-x-embodiment", "open-x-embodiment-dataset",
             "openx-embodiment-dataset", "open-x-embodiment-oxe", "open-x-embodiment-collaboration")}


def canonical(name: str) -> tuple[str, str, str | None]:
    """(key, full name, acronym). 'Foo Bar (FB)' and 'FB' share a key, and so do 'X' and 'X Dataset'."""
    name = re.sub(r"\s+(dataset|benchmark|model)$", "", name.strip(), flags=re.I) or name.strip()
    full, short = name, None
    m = re.match(r"^(.+?)\s*\(([^()\s]{2,12})\)$", name)
    if m:
        full, short = m.group(1).strip(), m.group(2)
    base = re.sub(r"\b(dataset|benchmark)\b", "", short or full, flags=re.I).strip()
    key = slug(base) or slug(short or full)
    return SAME_KEY.get(key, SAME_KEY.get(slug(full), key)), full, short

def quote_names(quote: str, name: str) -> bool:
    """Whether the quote names this dataset: its name, acronym or one of its known spellings, as whole words."""
    key, full, short = canonical(name)
    q = f"-{slug(quote)}-"
    spellings = {slug(full), slug(short or ""), key} | {k for k, v in SAME_KEY.items() if v == key}
    if any(s and f"-{s}-" in q for s in spellings):
        return True
    from .training import datasets_in  # the finder's catalog of spellings (e.g. Bridge-V2 for BridgeData V2)
    return any(canonical(t)[0] == key for t, _ in datasets_in(quote))


REFERENCES = re.compile(r"^(?:\d+\.?|[IVX]+\.)?\s*(references|r\s?eferences|bibliography)$", re.I)


APPENDIX = re.compile(r"^(APPENDIX|Appendix|APPENDICES|Appendices|SUPPLEMENTARY|Supplementary)\b|^[A-H](?:\.|\s)\s*[A-Z][A-Za-z-]+"
                      r"|^(APPENDIX|Appendix) ?[A-Z]\b")  # also run together: "APPENDIXA" (RoboVLMs)


def _heading_lines(page):
    """Each text line, split at the middle when it holds two columns: (top, x0, text)."""
    lines: dict[int, list] = {}
    for w in page.extract_words():
        lines.setdefault(round(w["top"]), []).append(w)
    for top in sorted(lines):
        ws = sorted(lines[top], key=lambda w: w["x0"])
        for col in ([w for w in ws if w["x0"] < page.width / 2], [w for w in ws if w["x0"] >= page.width / 2], ws):
            if col:
                yield col[0]["top"], col[0]["x0"], " ".join(w["text"] for w in col)


def _is_appendix_heading(text: str) -> bool:
    return (len(text) < 60 and "," not in text and "arxiv" not in text.lower()
            and not re.search(r"\b(19|20)\d\d\b", text) and not text.endswith(".")
            and not re.search(r"\b[A-Z]\.\s*[A-Z][a-z]|\bet al\b|\w\.\s", text[2:])  # an author or a citation
            and bool(APPENDIX.match(text)))


def references_start(pdf) -> tuple | None:
    """(page, top, x0, page width, end) for the reference list: its first 'References' heading line from page 2 on,
    and end = (page, top, x0) of the first appendix heading after it (None: the list runs to the last page)."""
    start = None
    for n, page in enumerate(pdf.pages[1:], 2):
        for top, x0, text in _heading_lines(page):
            if start is None:
                if REFERENCES.match(text):
                    start = (n, top, x0, page.width)
            elif _is_appendix_heading(text) and (n, _col(x0, page.width), top) > (
                    start[0], _col(start[2], start[3]), start[1]):
                return (*start, (n, top, x0))
    return (*start, None) if start else None


def _col(x0: float, width: float) -> int:
    return int(x0 >= width / 2)


def _after(page: int, box, mark: tuple, width: float) -> bool:
    """Whether a box comes at or after a (page, top, x0) mark in reading order (two columns allowed)."""
    p, top, x0 = mark
    if page != p:
        return page > p
    return (_col(box[0], width), box[1]) >= (_col(x0, width), top - 1)


def top_down(box, height: float) -> tuple:
    """A find_quote box (origin at the bottom left) measured from the top of the page, as headings are."""
    return box[0], height - box[3], box[2], height - box[1]


def in_references(refs, page: int, box) -> bool:
    """Whether a quote box (x0, top, x1, bottom, measured from the top of the page: see top_down) lies inside the
    reference list: on or after its heading, before any appendix heading."""
    if refs is None:
        return False
    start_page, top, x0, width, end = refs
    return _after(page, box, (start_page, top, x0), width) and not (end and _after(page, box, end, width))


TITLE_OVERRIDE = {
    "2212.06817": "RT-1: Robotics Transformer for Real-World Control at Scale",
    "2409.12514": "TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation",
    "2410.07864": "RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation",
    "2410.24164": "π0: A Vision-Language-Action Flow Model for General Robot Control",
    "2411.19650": "CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation",
    "2412.10345": "TraceVLA: Visual Trace Prompting Enhances Spatial-Temporal Awareness for Generalist Robotic Policies",
    "2503.19757": "Dita: Scaling Diffusion Transformer for Generalist Vision-Language-Action Policy",
    "2503.22020": "CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models",
    "2504.16054": "π0.5: a Vision-Language-Action Model with Open-World Generalization",
    "2504.19854": "NORA: A Small Open-Sourced Generalist Vision Language Action Model for Embodied Tasks",
    "2510.13626": "LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models",
}


def paper_title(pdf_path: Path) -> str:
    """The title: the biggest text on page 1, in the top half, in reading order. A size whose text is shorter
    than 3 words or 15 characters (a logo letter, a drop cap) is skipped for the next size down."""
    override = TITLE_OVERRIDE.get(Path(pdf_path).stem)
    if override:
        return override
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        words = [w for w in page.extract_words(extra_attrs=["size"]) if w["top"] < page.height / 2]
    for s in sorted({round(w["size"], 1) for w in words}, reverse=True):
        big = sorted((w for w in words if abs(w["size"] - s) <= 0.5), key=lambda w: (round(w["top"]), w["x0"]))
        text = " ".join(w["text"] for w in big).strip()
        if len(text.split()) >= 3 and len(text) >= 15:
            return text
    return ""


def paper_version(pdf_path: Path, arxiv_id: str) -> str | None:
    """The arXiv version, such as 'v4', from the rotated 'arXiv:<id>v<n>' stamp on page 1; None if absent."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        stamp = "".join(c["text"] for c in sorted((c for c in page.chars if not c.get("upright", True)),
                                                  key=lambda c: -c["top"]))
        text = stamp + " " + (page.extract_text() or "")
    m = re.search(re.escape(arxiv_id) + r"(v\d+)", text)
    return m.group(1) if m else None


def _same_ref(a: dict, b: dict) -> bool:
    """The same statement: same file, page and quote (or value)."""
    return (a.get("sha256") == b.get("sha256") and a.get("page") == b.get("page")
            and (a.get("quote") or a.get("value")) == (b.get("quote") or b.get("value")))


def add_ref(row: dict, ref: dict) -> bool:
    """Append ref to row['evidence'] unless the same (file, page, quote) is already there. True if appended."""
    if any(_same_ref(r, ref) for r in row["evidence"]):
        return False
    row["evidence"].append(ref)
    return True


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, str):
        v = json.loads(v)
    return [json.loads(x) if isinstance(x, str) and x.startswith("{") else x for x in v]


def merge_existing(old: dict | None, new: dict, list_columns: tuple[str, ...] = ()) -> None:
    """Merge a row this paper builds into the row already in the lake, so an upsert (which replaces list columns
    whole) never drops what earlier papers wrote. Old evidence keeps its order and indexes and new refs are
    appended; the existing title and description stay, other names become aliases; list columns are unioned."""
    if not old:
        return
    evidence = _as_list(old.get("evidence"))
    for ref in new.get("evidence", []):
        if not any(_same_ref(r, ref) for r in evidence):
            evidence.append(ref)
    new["evidence"] = evidence
    if "title" in new and old.get("title"):
        names = set(_as_list(old.get("aliases"))) | set(new.get("aliases", [])) | {new["title"]}
        new["title"] = old["title"]
        aliases = sorted(n for n in names if n and n != new["title"])
        if aliases:
            new["aliases"] = aliases
    if "description" in new and old.get("description"):
        new["description"] = old["description"]
    for col in list_columns:
        merged = _as_list(old.get(col))
        merged += [x for x in new.get(col, []) if x not in merged]
        new[col] = merged


def existing_highlights(annotated: Path) -> dict[int, list[tuple[float, float, float, float]]]:
    """The boxes of the highlights already in an annotated copy, by page counted from 1."""
    if not annotated.exists():
        return {}
    from pypdf import PdfReader
    boxes: dict[int, list] = {}
    for n, page in enumerate(PdfReader(annotated).pages, 1):
        for a in page.get("/Annots") or []:
            a = a.get_object()
            if a.get("/Subtype") == "/Highlight" and a.get("/Rect"):
                boxes.setdefault(n, []).append(tuple(float(v) for v in a["/Rect"]))
    return boxes


def new_marks(annotated: Path, marks: list[tuple], tol: float = 2.0) -> list[tuple]:
    """The marks not highlighted yet: drop one whose box is within tol points of a highlight on its page."""
    have = existing_highlights(annotated)
    keep = []
    for m in marks:
        page, box = m[0], m[3] if len(m) > 3 else None
        if box is not None and any(all(abs(a - b) <= tol for a, b in zip(box, h)) for h in have.get(page, [])):
            continue
        keep.append(m)
    return keep


def lake_keys(tools: KdbTools, kind: str) -> dict[str, str]:
    """Every row of this kind in the lake by the compact form of its key, title and each alias."""
    out: dict[str, str] = {}
    for row in tools.query_objects(CLASS[kind], None, 1000):
        iri = row["iri"]
        for name in [iri.rsplit("/", 1)[-1], row.get("title") or ""] + _as_list(row.get("aliases")):
            key = compact(canonical(name)[0]) if name else ""
            if key:
                out.setdefault(key, iri)
    return out


def _fold_into(into: dict, row: dict) -> None:
    """Fold one row's evidence, names and collection terms into another row of the same entity."""
    for ref in row["evidence"]:
        add_ref(into, ref)
    names = set(into.get("aliases", [])) | set(row.get("aliases", [])) | {row["title"]}
    aliases = sorted(n for n in names if n and n != into["title"])
    if aliases:
        into["aliases"] = aliases
    if "collection" in row:
        into["collection"] += [c for c in row["collection"] if c not in into["collection"]]


def merge_same_names(by_iri: dict[str, dict], lake: dict[str, str], paper_title: str = "") -> dict[str, str]:
    """One entity, one row: rows whose keys are equal after compact() become one row. Its iri is the lake's row
    if the lake has one, else the spelling the paper's title uses, then the one with the most evidence, then the
    one with the most capitals (SpatialVLA over Spatial vla), then the longest, then the first key alphabetically;
    its title stays and the other spellings become aliases. Returns {old iri: new iri} for every
    row that moved."""
    groups: dict[str, list[str]] = {}
    for iri in sorted(by_iri):
        groups.setdefault(compact(iri.rsplit("/", 1)[-1]), []).append(iri)
    moved: dict[str, str] = {}
    for c, iris in groups.items():
        target = lake.get(c) or sorted(iris, key=lambda i: (by_iri[i]["title"] not in paper_title,
                                                  -len(by_iri[i]["evidence"]), -sum(ch.isupper() for ch in by_iri[i]["title"]),
                                                  -len(by_iri[i]["title"]), i))[0]
        for iri in iris:
            if iri == target:
                continue
            row = by_iri.pop(iri)
            row["iri"] = target
            if target in by_iri:
                _fold_into(by_iri[target], row)
            else:
                by_iri[target] = row
            moved[iri] = target
    return moved


# The robot each benchmark runs on: LIBERO and CALVIN on a Franka Panda, SIMPLER on the Google robot or WidowX.
BENCHMARK_ROBOTS = {"calvin": {"franka-panda"}, "simpler": {"google-robot", "widowx-250"}}


def robot_fits(benchmark: str | None, robot: str) -> bool:
    if not benchmark:
        return True
    return robot in BENCHMARK_ROBOTS.get("libero" if benchmark.startswith("libero") else benchmark, {"franka-panda"})


def result_tag(quote: str, value: float) -> str:
    return hashlib.sha1(f"{quote}\x00{value}".encode()).hexdigest()[:6]


# Facts dropped one by one after review: (paper, page, quote).
DROP_FACTS = {
    # CoT-VLA cites this as evidence for OpenVLA, but it does not name OpenVLA.
    ("2503.22020", 6, "We evaluate our approach against four state-of-the-art baselines."),
    # DROID extracted as a model from this line; DROID is a dataset, and a model row of the same name fails
    # project.entity once the dataset row exists.
    ("2403.12945", 10, "Qualitatively, we find that policies co-trained with DROID perform smoother, more precise motions, "
                       "allowing them to solve long-horizon tasks like lentil cooking even in the presence of unseen "
                       "distractor objects."),
    # Real-robot results labelled as LIBERO / SIMPLER, found while reading LIBERO-Plus (results pass).
    ("2503.19757", 7, "Overall, Dita achieves a 63.8% success rate on two-step"),
    ("2501.15830", 16, "Our model with ZoeDepth achieves 72.7% ACC, surpassing models with sensordepth (70.5%) and "
                       "without depth (45.4%)."),
    # About LIBERO-Plus's own generalized training dataset, extracted as evidence for LIBERO. A fourth element
    # drops the fact only for that entity: the same sentence is the reviewed seed for the LIBERO-Plus dataset.
    ("2510.13626", 8, "Leveraging our highly automated generalization pipeline, we constructed an extensive training "
                      "dataset comprising over 20,000 successful trajectories.", "LIBERO"),
}
# Reviewed corrections to results-pass facts, by (paper, page, quote): the fields to set.
RESULT_FIXES = {
    ("2504.19854", 9, "As shown in Table 2, NORA-LONG achieves the highest average success rate (87.9%) across all "
                      "methods, demonstrating strong generalization in both short- and long-horizon scenarios."):
        {"task": "manipulation"},  # the average of all four LIBERO suites, not a long-horizon task
}
MANUAL_EVIDENCE = Path(__file__).resolve().parents[1] / "scripts" / "manual_evidence.json"


def manual_evidence(paper: Paper) -> list[Fact]:
    """Reviewed model evidence for this paper (scripts/manual_evidence.json); a quote not on its page raises."""
    rows = [r for r in json.loads(MANUAL_EVIDENCE.read_text()) if r["paper"] == paper.arxiv_id]
    if not rows:
        return []
    with pdfplumber.open(paper.pdf) as pdf:
        bad = [r for r in rows if not find_quote(pdf.pages[r["page"] - 1], r["quote"])]
    if bad:
        raise ValueError(f"manual evidence not verbatim on its page: {[(r['page'], r['quote'][:60]) for r in bad]}")
    return [Fact(kind="model", entity=r["entity"], page=r["page"], quote=r["quote"], sentence=r["quote"]) for r in rows]


# A name that is a category, not one model or dataset: "Vision-Language-Action (VLA) models", "VLAs", "models".
GENERIC_NAME = re.compile(r"(vision[- ]?language[- ]?action|vla)?s?\s*(\(vlas?\))?\s*(models?|policies|vlas?)?", re.I)


def benchmark_names(root) -> set[str]:
    """The compact names of every benchmark Term in the kDB: its title, preferred and other labels."""
    import yaml
    names = set()
    for page in Path(root, "ontology", "robotics", "benchmarks").glob("*.md"):
        meta = yaml.safe_load(page.read_text(encoding="utf-8")[3:].partition("\n---")[0]) or {}
        names |= {compact(n) for n in [meta.get("title"), meta.get("pref_label"), *(meta.get("alt_labels") or [])] if n}
    return names


def junk_entity(kind: str, name: str, benchmarks: set[str]) -> bool:
    """A model or dataset fact whose entity is a category, or a model fact named after a benchmark."""
    if kind not in ("model", "dataset") or not name.strip():
        return False
    return bool(GENERIC_NAME.fullmatch(name.strip())) or (kind == "model" and compact(name) in benchmarks)


def write_rows(ctx: Context, paper: Paper, facts: list[Fact], reviewed: set[tuple[str, str]] = frozenset(),
               skipped: list[dict] | None = None) -> list[str]:
    """reviewed: (quote, dataset) of hand-reviewed links, which need not name the dataset in the quote.
    skipped: if given, gets one entry per trained_on link dropped for want of a dataset row."""
    rows: dict[str, dict[str, dict]] = {"paper": {}, "model": {}, "dataset": {}, "result": {}}
    pending = []
    marks = []  # (page, quote, comment, bbox) for the highlights
    links = []
    benchmarks = benchmark_names(ctx.root)
    with pdfplumber.open(paper.pdf) as pdf:
        refs = references_start(pdf)
        in_refs = 0
        for f in facts:
            if {(paper.arxiv_id, f.page, f.quote), (paper.arxiv_id, f.page, f.quote, f.entity)} & DROP_FACTS:
                continue
            if f.kind not in rows or not 1 <= f.page <= len(pdf.pages):
                continue  # benchmarks are Terms, not rows
            if len(f.entity.split()) > 6 or f.entity.lower().startswith(("the ", "a ", "an ", "this ")):
                continue  # a phrase, not a name
            if junk_entity(f.kind, f.entity, benchmarks):
                print(f"skipped {f.kind} {f.entity!r} p{f.page}: a category or a benchmark, not one {f.kind}")
                continue
            boxes = find_quote(pdf.pages[f.page - 1], f.quote)
            if not boxes:
                continue  # the quote is not where the model said
            box = boxes[0]
            if box[3] - box[1] > 150:
                continue  # a box this tall is a false match, not one sentence
            if in_references(refs, f.page, top_down(box, pdf.pages[f.page - 1].height)):
                in_refs += 1
                continue  # a reference-list entry, not the paper's own statement
            ref = {"sha256": paper.sha256, "page": f.page, "bbox": box, "quote": f.quote}
            if f.kind == "result":
                if f.value is not None and f.metric and f.benchmark:
                    pending.append((f, ref, box))
                continue
            key, full, short = canonical(f.entity)
            iri = f"{ctx.iri_base}{TABLE[f.kind]}/{key}"
            row = rows[f.kind].setdefault(
                iri, {"iri": iri, "title": full, "names": set(), "description": f.sentence, "evidence": [],
                      **({"collection": []} if f.kind == "dataset" else {})})
            row["names"] |= {n for n in (f.entity.strip(), full, short) if n}
            if len(full) > len(row["title"]):
                row["title"] = full  # prefer the spelled-out name as the title
            add_ref(row, ref)
            if (f.kind == "model" and f.trained_on and f.role and (f.quote, f.trained_on) not in reviewed
                    and not quote_names(f.quote, f.trained_on)):
                print(f"skipped link {key} -> {canonical(f.trained_on)[0]}: the quote does not name {f.trained_on}")
            elif f.kind == "model" and f.trained_on and f.role:
                links.append((iri, f"{ctx.iri_base}datasets/{canonical(f.trained_on)[0]}", f.role, ref,
                              (f.entity, f.trained_on)))
            if f.kind == "dataset":
                for c in f.collection:
                    if COLLECTION[c] not in row["collection"]:
                        row["collection"].append(COLLECTION[c])
            marks.append((f.page, f.quote, f"{f.kind}: {f.entity}", box))

    if in_refs:
        print(f"skipped {in_refs} fact(s) quoted from the reference list (from page {refs[0]})")
    for by_iri in (rows["model"], rows["dataset"]):
        for row in by_iri.values():
            aliases = sorted(n for n in row.pop("names") if n != row["title"])
            if aliases:
                row["aliases"] = aliases

    # Rows another paper already wrote: merge, never replace (earlier evidence keeps its indexes).
    lake_rows = KdbTools(ctx.root, ctx=ctx)
    # Two spellings of one name (equal after compact()) make one row, here and with a row already in the lake.
    lake_datasets = lake_keys(lake_rows, "dataset")
    title = paper_title(paper.pdf) or ""
    moved = merge_same_names(rows["model"], lake_keys(lake_rows, "model"), title)
    moved |= merge_same_names(rows["dataset"], lake_datasets, title)
    for iri, row in rows["model"].items():
        merge_existing(lake_rows.get_object(iri), row)
    for iri, row in rows["dataset"].items():
        merge_existing(lake_rows.get_object(iri), row, ("collection",))

    for iri in [i for i, r in rows["dataset"].items() if not r["collection"]]:
        print(f"skipped dataset {iri}: no quote states how it was collected")
        del rows["dataset"][iri]

    trained: dict[str, dict] = {}
    for m_iri, d_iri, role, ref, (model_name, dataset_name) in links:
        m_iri, d_iri = moved.get(m_iri, m_iri), moved.get(d_iri, d_iri)
        if d_iri not in rows["dataset"]:
            c = compact(d_iri.rsplit("/", 1)[-1])
            d_iri = next((i for i in rows["dataset"] if compact(i.rsplit("/", 1)[-1]) == c), None) or lake_datasets.get(c) or next(
                (i for i in rows["dataset"] if d_iri.startswith(i + "-") or i.startswith(d_iri + "-")), d_iri)
        known_dataset = d_iri in rows["dataset"] or d_iri in lake_datasets.values()
        if m_iri not in rows["model"] or not known_dataset:
            side = "model" if m_iri not in rows["model"] else "dataset (no row here or in the lake)"
            print(f"skipped link {m_iri.rsplit('/', 1)[-1]} -> {d_iri.rsplit('/', 1)[-1]}: no {side} row")
            if skipped is not None and m_iri in rows["model"]:
                skipped.append({"paper": paper.arxiv_id, "model": model_name, "dataset": dataset_name,
                                "dataset_key": d_iri.rsplit("/", 1)[-1], "page": ref["page"]})
            continue
        t_iri = f"{ctx.iri_base}trained-on/{m_iri.rsplit('/', 1)[-1]}/{d_iri.rsplit('/', 1)[-1]}"
        row = trained.setdefault(t_iri, {"iri": t_iri, "model": m_iri, "dataset": d_iri,
                                         "role": ROLE[role], "evidence": []})
        add_ref(row, ref)
    for t_iri, row in trained.items():
        old = lake_rows.get_object(t_iri)
        merge_existing(old, row)
        if old and old.get("role"):
            row["role"] = old["role"]  # the role an earlier paper stated stays
    rows["trained_on"] = trained

    from collections import Counter
    def common(attr):
        c = Counter(getattr(x, attr) for x in facts if getattr(x, attr))
        return c.most_common(1)[0][0] if c else None
    emb_default, task_default = common("embodiment"), common("task")
    
    seen_results: dict[tuple, str] = {}  # result key -> the row that already states it
    for f, ref, box in pending:
        m_iri = f"{ctx.iri_base}models/{canonical(f.entity)[0]}"
        m_iri = moved.get(m_iri, m_iri)
        if m_iri not in rows["model"]:
            print(f"skipped result for {f.entity}: no model row")
            continue
        emb, task = f.embodiment or emb_default, f.task or task_default
        if not emb or not task:
            print(f"skipped result {f.value} for {f.entity}: no task or robot stated in the paper")
            continue
        if not robot_fits(f.benchmark, emb):
            print(f"skipped result {f.value} for {f.entity}: robot {emb} does not run {f.benchmark}")
            continue
        sig = (m_iri, suite_ := (f.suite or f.benchmark), task, emb, f.perturbation, f.metric, f.value)
        if sig in seen_results:
            # Same result stated again: one row, with this quote as a further evidence entry.
            if add_ref(rows["result"][seen_results[sig]], ref):
                marks.append((f.page, f.quote, f"result: {f.entity}", box))
            continue
        suite = f.suite or f.benchmark
        tag = result_tag(f.quote, f.value)  # two numbers in one quote are two rows
        r_iri = (f"{ctx.iri_base}results/{paper.arxiv_id}/{m_iri.rsplit('/', 1)[-1]}/"
                 f"{suite}-{task}-{emb}-{f.perturbation or 'none'}-{tag}")
        if r_iri in rows["result"]:
            continue
        seen_results[sig] = r_iri
        row = {"iri": r_iri, "title": f"{rows['model'][m_iri]['title']} on {suite} ({f.value})", "model": m_iri,
               "benchmark": BENCHMARK[f.benchmark], "suite": BENCHMARK[suite], "task": TASK[task],
               "embodiment": EMBODIMENT[emb], "value": f.value, "metric": f.metric,
               "trials_reported": f.trials is not None, "evidence": [ref]}
        if f.perturbation:
            row["perturbation"] = PERTURBATION[f.perturbation]
        if f.trials is not None:
            row["trials"] = f.trials
        rows["result"][r_iri] = row
        marks.append((f.page, f.quote, f"result: {f.entity}", box))

    kept = {(ref["page"], ref["quote"]) for by in rows.values() for r in by.values() for ref in r.get("evidence", [])}
    seen_marks = set()
    marks = [m for m in marks if (m[0], m[1]) in kept
             and not ((m[0], m[1]) in seen_marks or seen_marks.add((m[0], m[1])))]  # one highlight per quote

    p_iri = f"{ctx.iri_base}papers/{paper.arxiv_id}"
    rows["paper"][p_iri] = {"iri": p_iri, "arxiv_id": paper.arxiv_id, "media": paper.sha256,
                            "title": paper_title(paper.pdf) or f"arXiv:{paper.arxiv_id}"}
    version = paper_version(paper.pdf, paper.arxiv_id)
    if version:
        rows["paper"][p_iri]["version"] = version
    else:
        print(f"no arXiv version stamp found in {paper.pdf.name}; version left unset")

    # 1. Highlight the quotes in the annotated copy (existing highlights are kept).
    annotated = ctx.root / "annotated" / f"{paper.arxiv_id}.pdf"
    annotated.parent.mkdir(exist_ok=True)
    marks = new_marks(annotated, marks)  # a re-ingest must not highlight the same quote twice
    found = highlight(paper.pdf, annotated, marks) if marks or not annotated.exists() else []
    if not all(found):
        print(f"warning: {found.count(False)} quote(s) not found when highlighting")

    # 2. One table at a time, with a fresh dry run right before each submit.
    written = []
    for kind in ("paper", "model", "dataset", "trained_on", "result"):
        by_iri = rows.get(kind, {})
        if not by_iri:
            continue
        params = {"class_iri": CLASS[kind], "rows": list(by_iri.values())}
        plan = UpsertObjects().dry_run(ctx, params)
        UpsertObjects().submit(ctx, params, plan)
        written += [f"{TABLE[kind]}/{iri}" for iri in by_iri]

    # 3. Register the highlighted copy as an annotation of the original.
    RegisterMedia().submit(ctx, {"path": str(annotated), "origin": "highlighted by kdb ingest",
                                 "annotates": paper.sha256})
    return written