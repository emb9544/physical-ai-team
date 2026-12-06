"""ask "<question>": answer from your lake alone, citing evidence for every sentence.

What the starter does: an agent that reads the rows of the VLA tables with three tools from
kdb-tools (list_classes, query_objects and get_object), and an answer whose every claim names a
row and the entries of that row's evidence that support it. The validator sends back a claim
whose row or evidence entry does not exist. The agent cannot write: it has no action tools.

What is yours: better instructions, tools that search (by condition term, by benchmark, or with
SQL over the tables), printing the citations, --show, --save and the SQLite history.
"""

from __future__ import annotations

import functools

from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from .history import entries
from pathlib import Path
import re
import yaml

INSTRUCTIONS = (
    "You answer questions using only a lake of rows about vision-language-action robot models: papers, models, "
    "datasets, training links (trained_on) and results. Start with search_rows to find rows by name, then read "
    "the rows you need with get_object, including their evidence. Write each sentence of the answer as a claim "
    "that names one row by its iri and the indexes of the evidence entries that state it. Cite only evidence "
    "whose quote or value really supports the sentence. Never answer from memory. If the rows do not contain the "
    "answer, set answerable to false, leave claims empty and say in note what is missing. "
    "If the rows state only part of the answer, answer that part with its claims and say in note what is "
    "missing; set answerable to false only when no row says anything relevant. A dataset row's collection "
    "field and its evidence quotes both count as statements of how it was collected."
    " If search_rows finds nothing, search again with a single name or keyword before concluding the lake has no answer. "
    "Citations: each claim states one fact and cites one evidence entry, at most two, whose quote or value itself "
    "states that fact; a reader must be able to check the sentence against the quote alone. Do not cite an entry "
    "only because it mentions the same model or dataset. Every number in a claim must appear in a cited quote or "
    "value. If a sentence needs facts from two rows, split it into two claims, one per row. Before answering, "
    "reread each cited quote and drop any claim it does not state."
    " Columns such as collection, role, task, benchmark, suite, embodiment, perturbation and model_class hold "
    "ontology term IRIs, not rows: the last part of the IRI names the term (.../collection/teleoperation means "
    "teleoperation), get_object on one returns its label and definition, and a claim about it cites the evidence "
    "of the row that holds it, never the term."
    " A claim that a model was trained on a dataset cites the trained_on row for that pair, not the model row."
    " Read each row once: what a tool returned stays in this conversation. Read only rows that can answer the question."
)
MAX_CITED = 2  # evidence entries one claim may cite
SEARCH_HITS, DESCRIPTION_CHARS = 20, 160  # search_rows returns names to read, not the rows themselves
# A number standing alone, not a digit inside a name such as RDT-1B, pi0 or GR00T N1; k, M, B, million scale it.
NUMBER = re.compile(r"(?<![\w.])(?<![A-Za-z]-)(\d[\d,]*(?:\.\d+)?)(\s?(?:thousand|million|billion)|[kKMB])?(?!\w)")
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}


def numbers(text: str) -> dict[float, str]:
    """The numbers a text states, by value, each with its spelling: 76,000 and 76k are both 76000."""
    found = {}
    for digits, unit in NUMBER.findall(text):
        digits = digits.rstrip(",")
        found[round(float(digits.replace(",", "")) * SCALE.get(unit.strip().lower(), 1), 6)] = digits + unit
    return found

class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


def problem(row: dict | None, c: Claim, datasets: set[str] = frozenset()) -> tuple[str, str] | None:
    """Why a claim's citation fails: a short reason and the message for the model; None when it passes.
    A claim that passes has its evidence indexes sorted and deduplicated. datasets: the lake's dataset names
    and aliases, lowercased; a training claim on a model row fails only when it names one of them."""
    if row is None:
        return "row does not exist", f"claim cites the row {c.object}, which does not exist"
    ents = entries(row)  # parsed: the lake may return evidence as JSON text
    unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(ents)]
    if unknown:
        return "no such evidence entry", f"{c.object} has no {', '.join(unknown)}; it has {len(ents)} evidence entries"
    cited = sorted(set(c.evidence))
    if len(cited) > MAX_CITED:
        return "too many entries cited", (f"the claim '{c.text}' cites {len(cited)} evidence entries; cite at most "
                                          f"{MAX_CITED}, only those whose quote states the sentence, or split the claim")
    said = " ".join(str(ents[i].get("quote") or ents[i].get("value") or "") for i in cited)
    missing = [n for v, n in numbers(c.text).items() if v not in numbers(said)]
    if missing:
        return "number not in the cited quote", (
            f"the claim '{c.text}' states {', '.join(missing)}, which no cited evidence entry of {c.object} states; "
            f"cite the entry that does or drop the number (a row's description is not evidence; a number from "
            f"another row goes in its own claim citing that row)")
    named = any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", c.text.lower()) for n in datasets)
    if named and TRAINING.search(c.text) and row.get("type", "").endswith("/model"):
        return "training claim not on a trained_on row", (
            f"the claim '{c.text}' says what a model was trained on: cite the trained_on row for that model and "
            f"dataset (search_rows with both names), not the model row {c.object}")
    if not row.get("type", "").endswith("/trained-on"):  # a link's quotes were checked at ingest to name its dataset
        names = _keys(" ".join(str(row.get(k) or "") for k in ("title", "aliases", "model", "dataset")))
        for i in cited:
            quote = str(ents[i].get("quote") or ents[i].get("value") or "")
            if len((_keys(c.text) & _keys(quote)) - names) < 2 and not set(numbers(c.text)) & set(numbers(quote)):
                return "quote does not state the claim", (
                    f"evidence[{i}] of {c.object} shares too few words with the claim '{c.text}': cite only "
                    f"entries whose quote states it, or drop the claim")
    c.evidence = cited
    return None


TRAINING = re.compile(r"\b(pre-?|co-?)?train(ed|s|ing)?\b|\bfine-?tun", re.I)


def _keys(text: str) -> set[str]:
    """Content words of a text, cut to 6 letters so teleoperated and teleoperation meet; short and stop words go."""
    return {w[:6] for w in re.findall(r"[a-z][a-z0-9]+", text.lower()) if len(w) > 3 and w not in STOP | WORDS}


WORDS = {"from", "into", "over", "more", "than", "also", "such", "using", "used", "uses", "their", "they", "these",
         "those", "which", "while", "were", "been", "being", "have", "has", "data", "dataset", "model", "https"}


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
    return wrapped

STOP = {"the", "a", "an", "is", "was", "were", "are", "what", "which", "how", "does", "do", "did", "of", "and",
        "in", "on", "to", "for", "with", "by", "it", "its", "this", "that", "about", "tell", "me"}

@functools.lru_cache(maxsize=4)
def _terms(root: str) -> dict[str, dict]:
    """Every ontology Term page of the kDB, by IRI: label, other labels, broader terms and definition."""
    found, labels_by_path = {}, {}
    for page in sorted(Path(root, "ontology").rglob("*.md")):
        text = page.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        head, _, body = text[3:].partition("\n---")
        meta = yaml.safe_load(head) or {}
        if meta.get("type") != "Term" or not meta.get("iri"):
            continue
        definition = " ".join(line for line in body.strip().splitlines() if line and not line.startswith("[^"))
        found[meta["iri"]] = {"iri": meta["iri"], "is": "an ontology term, not a lake row; it has no evidence to cite",
                              "pref_label": meta.get("pref_label") or meta.get("title"),
                              "alt_labels": meta.get("alt_labels") or [], "broader": meta.get("broader") or [],
                              "definition": re.sub(r"\[\^[^\]]+\]", "", definition).strip()}
        labels_by_path["/" + page.relative_to(root).as_posix()] = found[meta["iri"]]["pref_label"]
    for t in found.values():  # broader links are page paths; show their labels
        t["broader"] = [labels_by_path.get(b, b) for b in t["broader"]]
    return found


def make_agent(model, settings: dict | None = None, retries: int = 2) -> Agent[KdbTools, Answer]:
    """Add your own tools with @agent.tool; query_objects returns at most 50 rows unless asked for more."""
    agent = Agent(model, deps_type=KdbTools, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool(sequential=True)
    @_retry
    def list_classes(ctx: RunContext[KdbTools]) -> list[dict]:
        """Every class with its status and the table that holds its rows."""
        return ctx.deps.list_classes()

    @agent.tool(sequential=True)
    @_retry
    def query_objects(ctx: RunContext[KdbTools], class_iri: str, where: dict[str, str] | None = None,
                      limit: int = 50) -> list[dict]:
        """Rows of a class's table. where maps column names to values the column must equal, compared as text."""
        return ctx.deps.query_objects(class_iri, where, limit)

    @agent.tool(sequential=True)
    @_retry
    def get_object(ctx: RunContext[KdbTools], iri: str) -> dict | None:
        """The row with this iri, from whichever class's table holds it; for an ontology term IRI (such as a
        collection, role, task or benchmark value) the term's label and definition; or null."""
        row = ctx.deps.get_object(iri)
        if row is None:
            return _terms(str(ctx.deps.root)).get(iri)
        return row

    @agent.tool(sequential=True)
    @_retry
    def search_rows(ctx: RunContext[KdbTools], text: str) -> list[dict]:
        """Rows whose title, aliases, description or iri match the words of the text, best matches first,
        across papers, models, datasets, training links, results and analyses. Use short names such as
        'CALVIN' or 'MCIL', not a whole question. Read a hit with get_object."""
        words = [w for w in re.findall(r"[a-z0-9.\-]+", text.lower()) if w not in STOP]
        scored = []
        for cls in ("paper", "model", "dataset", "trained-on", "result", "analysis"):
            for row in ctx.deps.query_objects(f"https://kdb.aegean.ai/vla/classes/{cls}", None, 500):
                blob = " ".join(str(row.get(k) or "") for k in
                                ("iri", "title", "aliases", "description", "model", "dataset", "role")).lower()
                score = sum(w in blob for w in words)
                if score:
                    hit = {k: row[k] for k in ("iri", "title", "aliases", "description", "model", "dataset",
                                               "role", "value", "metric") if row.get(k) is not None}
                    if len(hit.get("description", "")) > DESCRIPTION_CHARS:
                        hit["description"] = hit["description"][:DESCRIPTION_CHARS] + "..."
                    hit["evidence_entries"] = len(entries(row))
                    scored.append((score, hit))
        scored.sort(key=lambda s: -s[0])
        return [h for _, h in scored[:SEARCH_HITS]]


    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        datasets = {n.lower() for r in ctx.deps.query_objects("https://kdb.aegean.ai/vla/classes/dataset", None, 500)
                    for n in [r.get("title"), *(r.get("aliases") or [])] if n}
        found = [(c, problem(ctx.deps.get_object(c.object), c, datasets)) for c in answer.claims]
        bad = [(c, why) for c, why in found if why]
        if not bad:
            return answer
        if ctx.retry < ctx.max_retries:  # not the last try: send the first problem back
            raise ModelRetry(bad[0][1][1])
        # The last try: keep only the claims that pass; with none left, the lake has no checked answer.
        reasons = ", ".join(sorted({why[0] for _, why in bad}))
        kept = [c for c, why in found if not why]
        note = f"Dropped {len(bad)} claim(s) whose evidence did not pass the check ({reasons})."
        if not kept:
            return Answer(answerable=False, claims=[], note=f"{note} No claim was left.")
        return Answer(answerable=answer.answerable, claims=kept, note=" ".join(filter(None, [answer.note, note])))

    return agent


def run(agent: Agent[KdbTools, Answer], ctx: Context, question: str):
    """The whole run: its output, token usage and every message, for the history."""
    return agent.run_sync(question, deps=KdbTools(ctx.root, ctx=ctx))


def answer(agent: Agent[KdbTools, Answer], ctx: Context, question: str, runs: list | None = None) -> Answer:
    """The answer. Pass a list as runs to also get the whole run back (usage, messages) for the history."""
    r = run(agent, ctx, question)
    if runs is not None:
        runs.append(r)
    return r.output
