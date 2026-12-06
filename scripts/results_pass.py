"""A results-only extraction pass, on the pages that hold benchmark results:

    uv run python scripts/results_pass.py --pages-only kdb/papers/*.pdf
    uv run python scripts/results_pass.py --model openai/gpt-4.1-mini --workers 4 --max-usd 1 kdb/papers/<id>.pdf ...

Pages are chosen by rules (no model call): a page that names CALVIN, LIBERO or SIMPLER and holds a table of
numbers, or a page with a table caption and result numbers, in a paper with at least one benchmark page.
Reference-list pages are never chosen. Each chunk (at most 2 consecutive pages) is cached as
facts-cache/<id>.results/<firstpage>.json; facts-cache/<id>.results.json is written only when every chunk of the
paper succeeded, and `kdb ingest` reads it (ingest.results_facts). The model comes from --model; kdb.toml gives
only base_url and the API key, and is never written.

Every accepted result has ontology Terms for benchmark, suite, task and embodiment (the output type allows no
other value), a quote found verbatim on its page by find_quote, the value's digits in the quote, an embodiment
that fits the benchmark, and a model that has a row in this paper.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import asyncio
import threading
from pathlib import Path

import pdfplumber
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.usage import RunUsage, UsageLimits

from kdb_tools.agent import Chunk, Quote
from kdb_tools.locate import find_quote
from kdbagent import ingest as I
from kdbagent import training

BENCH = re.compile(r"\b(CALVIN|LIBERO|SIMPLER|SimplerEnv|Simpler Env|SIMPLER-Env)\b")  # case matters: "simpler" is a word
CAPTION = re.compile(r"\b(Table|TABLE|Tab\.)\s*[IVX\d]+")
NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d+)?\s?%|(?<![\w.])\d{1,3}\.\d+(?![\d.])")
RESULT_WORDS = re.compile(r"success rate|avg\.? len|average length|tasks? completed|\bSR\b", re.I)
FITS = {"calvin": {"franka-panda"}, "simpler": {"google-robot", "widowx-250"}}  # libero*: franka-panda
MAX_PER_PAPER = 8
APPENDIX_LINE = re.compile(r"^(APPENDIX|Appendix)\s*[A-Z]?\b|^Supplementary (Material|Table)")
CACHE = Path("facts-cache")
REJECTED: dict[tuple, list[str]] = {}


# ---------- page selection (no model) ----------

def page_kinds(pdf) -> dict[int, str]:
    """body, references or appendix for each page, from the References heading and the first appendix heading."""
    refs = I.references_start(pdf)
    kinds = {}
    appendix_from = refs[4][0] if refs and refs[4] else None
    for n in range(1, len(pdf.pages) + 1):
        kind = "body"
        if refs and n > refs[0]:
            # ingest's heading test misses run-together headings such as "APPENDIXA" (RoboVLMs): catch them here
            if appendix_from is None or n < appendix_from:
                if any(APPENDIX_LINE.match(t) for _, _, t in I._heading_lines(pdf.pages[n - 1])):
                    appendix_from = n
            kind = "appendix" if appendix_from and n >= appendix_from else "references"
        kinds[n] = kind
    return kinds


def select_pages(pdf_path: Path) -> list[dict]:
    """The pages worth a results call, each {page, kind, bench, numbers}; [] for a paper with no benchmark page."""
    out = []
    with pdfplumber.open(pdf_path) as pdf:
        kinds = page_kinds(pdf)
        for n, page in enumerate(pdf.pages, 1):
            if kinds[n] == "references":
                continue
            text = page.extract_text() or ""
            nums = len(NUMBER.findall(text))
            bench = bool(BENCH.search(text))
            table = nums >= 8
            headline = n <= 2 and bench and re.search(r"\d(?:\.\d+)?\s?%", text)  # abstract or intro claim
            if (bench and table) or headline or (
                    CAPTION.search(text) and (len(RESULT_WORDS.findall(text)) >= 2 or nums >= 12)):
                out.append({"page": n, "kind": kinds[n], "bench": bench, "numbers": nums})
    return out if any(p["bench"] for p in out) else []


def chunks_of(pages: list[int]) -> list[list[int]]:
    chunks: list[list[int]] = []
    for n in pages:
        if chunks and n == chunks[-1][-1] + 1 and len(chunks[-1]) < 2:
            chunks[-1].append(n)
        else:
            chunks.append([n])
    return chunks


# ---------- the model call ----------

class ResultFact(Quote):
    entity: str = Field(description="the model the number is for, named as the paper names it")
    value: float = Field(description="the number exactly as reported, such as 97.1 for 97.1%")
    metric: str = Field(description="what the number measures, such as 'success rate (%)' or 'average length'")
    benchmark: I.BenchmarkName
    suite: I.BenchmarkName = Field(description="the suite, such as libero-spatial; the benchmark itself if none")
    task: I.TaskName
    embodiment: I.EmbodimentName
    perturbation: I.PerturbationName | None = None
    trials: int | None = Field(default=None, description="the number of trials or episodes, only if stated")


class ResultFacts(BaseModel):
    results: list[ResultFact] = Field(default_factory=list)


INSTRUCTIONS = (
    "You read pages of a robot-learning paper and return its headline benchmark results: the numbers a model scores "
    "on CALVIN, LIBERO (or one of its suites: libero-spatial, libero-object, libero-goal, libero-long, libero-90) or "
    "SIMPLER. Return at most 8, the paper's own models first, then baselines from the same table. For each: the "
    "model, the value as printed, the metric, benchmark, suite (the benchmark itself if it has none), task, robot "
    "(LIBERO and CALVIN use franka-panda; SIMPLER uses google-robot or widowx-250), trials if stated, the page, and "
    "a quote: one sentence of the running text or of a table or figure caption, copied word for word, that "
    "contains the value. A table row is not a quote; a number that appears only in a table cannot be returned. "
    "Skip real-robot experiments and any number not on these benchmarks. Return an empty list if the pages have "
    "none. LIBERO-Plus (benchmark and suite libero-plus) is LIBERO under perturbations: for a number on one "
    "perturbation give it as perturbation (camera-viewpoint, robot-initial-state, language-instruction, "
    "light-conditions, background-texture, sensor-noise, object-layout); leave perturbation empty for an overall "
    "score."
)


LIBERO_SUITES = {"libero-spatial", "libero-object", "libero-goal", "libero-long", "libero-90"}


def _value_forms(v: float) -> set[str]:
    forms = {f"{v:g}", f"{v:.1f}", f"{v:.2f}", f"{v:.3f}"}
    if 0 < v <= 1:
        forms |= {f"{v * 100:g}", f"{v * 100:.1f}"}
    return forms


def is_change(value: float, quote: str) -> bool:
    """The number is a difference, not a score: "by 11.1%", "an 18.5% increase", "5%-15% improvements"."""
    for s in _value_forms(value):
        v = re.escape(s)
        if re.search(rf"\bby\s+{v}\b|(?<![\d.]){v}\s?%?\s+(increase|improvement|gain|boost|higher|more|lower|drop)"
                     rf"|(?<![\d.]){v}\s?%?\s?[-–]\s?\d|\d\s?%?\s?[-–]\s?{v}(?![\d.])", quote, re.I):
            return True
    return False


def attribution(entity: str, value: float, quote: str, own: set[str]) -> list[str]:
    """The quote must name the model (or say our/we for one of the paper's own models) and give a score."""
    out = []
    key, cq = I.compact(I.canonical(entity)[0]), I.compact(quote)
    # "our" also run together with the next word, as some PDFs' text is ("ourmethodachieves"); not "four", "your"
    if key not in cq and not (key in own and re.search(r"(?:^|[^a-z])our|\bwe\b", quote, re.I)):
        out.append(f"the quote does not name {entity}")
    if is_change(value, quote):
        out.append(f"{value} is a change (improvement or gap) in the quote, not a score")
    return out


def own_keys(pdf_path: Path) -> set[str]:
    return {I.compact(I.canonical(n)[0]) for n in training.OWN.get(pdf_path.stem, [])}


def problems(f: ResultFact, chunk: Chunk, pdf, models: set[str]) -> list[str]:
    out = []
    if f.page not in chunk.pages:
        return [f"page {f.page} is not one of the pages you were given ({chunk.pages})"]
    if not find_quote(pdf.pages[f.page - 1], f.quote):
        out.append(f"page {f.page}: {f.quote!r} is not a sentence on that page word for word (a table row does not "
                   "count: quote a sentence of the text or a caption that states the number)")
    if not any(re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", f.quote) for s in _value_forms(f.value)):
        out.append(f"{f.value} does not appear in the quote {f.quote!r}")
    if f.embodiment not in FITS.get(f.benchmark, {"franka-panda"}):
        out.append(f"{f.embodiment} is not a robot of {f.benchmark}")
    if f.suite != f.benchmark and not (f.benchmark == "libero" and f.suite in LIBERO_SUITES):
        out.append(f"suite {f.suite} does not belong to benchmark {f.benchmark}")
    out += attribution(f.entity, f.value, f.quote, own_keys(chunk.document))
    if I.compact(I.canonical(f.entity)[0]) not in models:
        out.append(f"{f.entity!r} is not one of this paper's models: {sorted(set(models.values()))}")
    return out


def paper_models(pdf_path: Path) -> dict[str, str]:
    """{compact key: the paper's name} for the models this paper writes rows for (main cache, finder and reviewed
    facts, OWN table); the OWN table's spelling wins."""
    cache = CACHE / f"{pdf_path.stem}.json"
    facts = [I.Fact.model_validate(x) for x in json.loads(cache.read_text())] if cache.exists() else []
    tj = CACHE / f"{pdf_path.stem}.training.json"
    facts += (training.as_facts(tj) if tj.exists() else []) + training.manual_facts(pdf_path)
    benchmarks = I.benchmark_names(Path(__file__).resolve().parents[1] / "kdb")
    names = training.OWN.get(pdf_path.stem, []) + [f.entity for f in facts if f.kind == "model"
                                                     and not I.junk_entity("model", f.entity, benchmarks)]
    out: dict[str, str] = {}
    for n in names:
        out.setdefault(I.compact(I.canonical(n)[0]), n)
    return out


def make_agent(model, models: dict[str, str]) -> Agent[Chunk, ResultFacts]:
    names = "; ".join(sorted(set(models.values())))
    agent = Agent(model, deps_type=Chunk, output_type=ResultFacts, retries=5, instructions=INSTRUCTIONS + (
        f" Only these models have a row in this paper: {names}. Name each result's model exactly as in that "
        "list; skip results of any other model."))

    @agent.output_validator
    def checked(ctx: RunContext[Chunk], out: ResultFacts) -> ResultFacts:
        with pdfplumber.open(ctx.deps.document) as pdf:
            bad = [f"{f.entity} {f.value}: " + "; ".join(p) for f in out.results
                   if (p := problems(f, ctx.deps, pdf, models))]
        if bad:
            REJECTED.setdefault((ctx.deps.document.stem, tuple(ctx.deps.pages)), []).extend(bad)
            raise ModelRetry("Fix or drop these results and return the whole list again:\n" + "\n".join(bad))
        return out

    return agent


class Spend:
    def __init__(self, cap: float, price_in: float, price_out: float):
        self.cap, self.pin, self.pout = cap, price_in, price_out
        self.lock = threading.Lock()
        self.usd = 0.0
        self.requests = self.tokens_in = self.tokens_out = 0

    def add(self, u: RunUsage) -> float:
        with self.lock:
            self.requests += u.requests
            self.tokens_in += u.input_tokens
            self.tokens_out += u.output_tokens
            cost = u.input_tokens * self.pin / 1e6 + u.output_tokens * self.pout / 1e6
            self.usd += cost
            return cost

    def over(self) -> bool:
        with self.lock:
            return self.usd >= self.cap


async def run_chunk(agent, pdf_path: Path, pages: list[int], spend: Spend, request_limit: int) -> tuple[list[dict] | None, dict]:
    with pdfplumber.open(pdf_path) as pdf:
        prompt = "\n".join(f"=== page {n} ===\n{pdf.pages[n - 1].extract_text() or ''}" for n in pages)
    u = RunUsage()
    got, err = None, ""
    try:
        res = await agent.run(prompt, deps=Chunk(pdf_path, pages), usage=u,
                              usage_limits=UsageLimits(request_limit=request_limit))
        got = [r.model_dump() for r in res.output.results]
    except Exception as e:  # a chunk the model could not answer is skipped, not cached, and retried next run
        err = f"{type(e).__name__}: {str(e)[:160]}"
    cost = spend.add(u)
    why = REJECTED.get((pdf_path.stem, tuple(pages)), [])
    return got, {"pages": pages, "rejected": why[-6:], "requests": u.requests, "in": u.input_tokens, "out": u.output_tokens,
                 "usd": round(cost, 5), "error": err, "accepted": None if got is None else len(got)}


def keep_best(results: list[dict], own: set[str]) -> list[dict]:
    seen, out = set(), []
    for r in sorted(results, key=lambda r: I.compact(I.canonical(r["entity"])[0]) not in own):
        key = (I.compact(r["entity"]), r["suite"], r["metric"], r["value"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out[:MAX_PER_PAPER]


def as_fact(r: dict, models: dict[str, str] | None = None) -> dict:
    """A results-pass row as a main-cache Fact (kind result), which write_rows already knows; the model is named
    as the paper's model row names it."""
    entity = (models or {}).get(I.compact(I.canonical(r["entity"])[0]), r["entity"])
    return I.Fact(quote=r["quote"], page=r["page"], entity=entity, kind="result",
                  sentence=f"{entity} scores {r['value']} {r['metric']} on {r['suite']}.", value=r["value"],
                  metric=r["metric"], task=r["task"], benchmark=r["benchmark"], suite=r["suite"],
                  embodiment=r["embodiment"], perturbation=r["perturbation"], trials=r["trials"]).model_dump()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("pdfs", nargs="+", type=Path)
    p.add_argument("--pages-only", action="store_true", help="print the chosen pages; no model call")
    p.add_argument("--model", default="openai/gpt-4.1-mini")
    p.add_argument("--config", type=Path, default=Path("kdb.toml"), help="read for base_url and the API key only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-usd", type=float, default=1.0)
    p.add_argument("--request-limit", type=int, default=6, help="model requests per chunk, retries included")
    p.add_argument("--price-in", type=float, default=0.40, help="USD per million input tokens")
    p.add_argument("--price-out", type=float, default=1.60, help="USD per million output tokens")
    p.add_argument("--pages", type=int, nargs="+", help="read only these pages (the paper's numbers in sentences)")
    p.add_argument("--held-out", action="store_true", help="allow 2510.13626, the paper of Submission 2")
    p.add_argument("--report", type=Path, help="write every chunk's numbers and every rejection here (JSON)")
    args = p.parse_args()
    pdfs = [x for x in args.pdfs if args.held_out or x.stem != "2510.13626"]

    plan = {}
    for pdf in pdfs:
        sel = select_pages(pdf)
        if args.pages:  # chosen by hand: every page given, whether or not the rule would pick it
            sel = [{"page": n, "kind": "body", "bench": True, "numbers": 0} for n in args.pages]
        plan[pdf] = sel
        if args.pages_only:
            own = ", ".join(training.OWN.get(pdf.stem, [])) or "-"
            desc = " ".join(f"{s['page']}{'*' if s['bench'] else ''}{'(app)' if s['kind'] == 'appendix' else ''}"
                            for s in sel) or "none"
            print(f"{pdf.stem} | {own} | {len(chunks_of([s['page'] for s in sel]))} chunks | {desc}")
    if args.pages_only:
        print("* names CALVIN/LIBERO/SIMPLER; (app) after the first appendix heading")
        return 0

    from kdb_tools import config
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    cfg = config.load(args.config)
    model = OpenAIChatModel(args.model, provider=OpenAIProvider(base_url=cfg.base_url, api_key=cfg.api_key))
    spend = Spend(args.max_usd, args.price_in, args.price_out)

    jobs = []
    for pdf, sel in plan.items():
        models = paper_models(pdf)
        agent = make_agent(model, models)
        part = CACHE / f"{pdf.stem}.results"
        for pages in chunks_of([s["page"] for s in sel]):
            jobs.append((pdf, pages, agent, part / f"{pages[0]}.json"))

    gate = asyncio.Semaphore(args.workers)

    async def work(job):
        pdf, pages, agent, f = job
        if f.exists():
            return pdf, pages, json.loads(f.read_text()), {"pages": pages, "cached": True}
        async with gate:
            if spend.over():
                return pdf, pages, None, {"pages": pages, "error": "budget reached; not run"}
            got, info = await run_chunk(agent, pdf, pages, spend, args.request_limit)
        if got is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(got, indent=1))
        return pdf, pages, got, info

    async def run_all():
        return await asyncio.gather(*(work(j) for j in jobs))

    done = asyncio.run(run_all())

    by_paper: dict[Path, list] = {}
    for pdf, pages, got, info in done:
        print(f"{pdf.stem} pages {pages}: {json.dumps(info)}")
        by_paper.setdefault(pdf, []).append(got)
    for pdf, gots in by_paper.items():
        out = CACHE / f"{pdf.stem}.results.json"
        if any(g is None for g in gots):
            print(f"{pdf.stem}: not writing {out}: {sum(g is None for g in gots)} chunk(s) failed; rerun to retry")
            continue
        own = {I.compact(I.canonical(n)[0]) for n in training.OWN.get(pdf.stem, [])}
        found = [r for g in gots for r in g]
        rows = [r for r in found if not attribution(r["entity"], r["value"], r["quote"], own)]
        if len(rows) < len(found):
            print(f"{pdf.stem}: {len(found) - len(rows)} cached result(s) fail the attribution check: "
                  + "; ".join(f"{r['entity']} {r['value']}" for r in found if r not in rows))
        rows = keep_best(rows, own)
        models = paper_models(pdf)
        out.write_text(json.dumps([as_fact(r, models) for r in rows], indent=1))
        print(f"{pdf.stem}: {len(rows)} results -> {out}")
    if args.report:
        args.report.write_text(json.dumps({"chunks": [dict(info, paper=pdf.stem) for pdf, _, _, info in done],
                                           "rejected": {f"{k[0]} {list(k[1])}": v for k, v in REJECTED.items()},
                                           "usd": spend.usd, "requests": spend.requests}, indent=1))
    print(f"TOTAL requests {spend.requests}, tokens in {spend.tokens_in}, out {spend.tokens_out}, "
          f"cost ${spend.usd:.4f} (at ${args.price_in}/${args.price_out} per M)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
