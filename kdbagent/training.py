"""Training-sentence finder: what a paper's OWN models were trained on, found by rules, with no model calls.

The main extraction rarely fills trained_on, and a model asked for training links returned unsupported ones.
This pass reads the PDF text itself and keeps only sentences that, all at once:

  * are body text (not a reference, caption or table row) inside one column of one page;
  * name a dataset from a fixed catalog;
  * state training with a role keyword (pretrain, co-train / co-fine-tune, fine-tune, LoRA, cross-embodiment);
  * are about the paper's own model: its name, or 'we/our' when the paper has exactly one own model,
    and no other library model is named;
  * are found on their page by kdb_tools.locate.find_quote, with a box no taller than one sentence.

A dataset gets a collection term only from a sentence that names it and says how its data was collected, through
a fixed keyword -> term mapping; otherwise no dataset fact is made, and its link waits until another paper has
written the dataset row (a second ingest loop resolves it).

Precision over recall: a sentence that is ambiguous is left out, with the reason recorded.
Output: facts-cache/<arxiv-id>.training.json, which ingest() turns into extra facts. It never changes the main
facts cache or the extraction INSTRUCTIONS.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pdfplumber
from kdb_tools.locate import find_quote

from .ingest import COLLECTION, ROLE, Fact, canonical

# Datasets a model can be trained on: title -> spellings. Short all-caps spellings match case-sensitively.
DATASETS: dict[str, list[str]] = {
    "Open X-Embodiment": ["Open X-Embodiment", "Open-X-Embodiment", "OpenX-Embodiment", "Open X Embodiment", "OXE",
                          "OpenX", "Open-X"],
    "BridgeData V2": ["BridgeData V2", "BridgeData v2", "BridgeDataV2", "Bridge V2", "Bridge-V2", "BridgeData",
                      "Bridge dataset"],
    "DROID": ["DROID"],
    "WebLI": ["WebLI"],
    "LIBERO": ["LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", "LIBERO-Long", "LIBERO-90", "LIBERO-10", "LIBERO"],
    "CALVIN": ["CALVIN"],
    "Ego4D": ["Ego4D"],
    "GNM": ["GNM"],
    "Something-Something V2": ["Something-Something V2", "Something-Something-v2", "SSv2"],
    "Language-Table": ["Language-Table", "Language Table"],
    "RoboMimic": ["RoboMimic", "robomimic"],
    "MimicGen": ["MimicGen"],
    "RoboTwin 2.0": ["RoboTwin 2.0", "RoboTwin2.0"],
    "Push-T": ["Push-T"],
    "Franka Kitchen": ["Franka Kitchen"],
    "RH20T": ["RH20T"],
    "AgiBot World": ["AgiBot World", "AgiBot-World"],
}

# Each library paper's own models, from the spec's library list (inputs page); papers that introduce a dataset
# or benchmark and no model have none.
OWN = {
    "2212.06817": ["RT-1"], "2304.13705": ["ACT"], "2303.04137": ["Diffusion Policy"],
    "2310.08864": ["RT-1-X", "RT-2-X"], "2307.15818": ["RT-2"], "2411.19650": ["CogACT"], "2405.12213": ["Octo"],
    "2406.09246": ["OpenVLA"], "2410.07864": ["RDT-1B"], "2412.14058": ["RoboVLMs"], "2409.12514": ["TinyVLA"],
    "2412.10345": ["TraceVLA"], "2410.24164": ["π0"], "2503.22020": ["CoT-VLA"], "2503.19757": ["Dita"],
    "2501.09747": ["π0-FAST"], "2503.14734": ["GR00T N1"], "2504.19854": ["NORA"], "2502.19645": ["OpenVLA-OFT"],
    "2509.09674": ["SimpleVLA-RL"], "2506.01844": ["SmolVLA"], "2501.15830": ["SpatialVLA"],
    "2505.06111": ["UniVLA"], "2504.16054": ["π0.5"],
    # LIBERO-Plus's own model is Table 2's "Ours (+PT)": OpenVLA-OFT post-trained on its generalized dataset, over
    # the baseline it calls OpenVLA-OFT_m (the official mix-SFT weights, p16), which is a different model.
    "2510.13626": ["OpenVLA-OFT_m+PT"],
}

# The library's models (spec, inputs page). A sentence that names one that is not the paper's own is skipped.
KNOWN_MODELS = ["RT-1", "RT-2", "RT-1-X", "RT-2-X", "ACT", "Diffusion Policy", "Octo", "OpenVLA", "OpenVLA-OFT",
                "RDT-1B", "RoboVLMs", "TinyVLA", "TraceVLA", "CogACT", "π0", "pi0", "π0.5", "pi0.5", "π0-FAST",
                "FAST", "CoT-VLA", "Dita", "GR00T N1", "GR00T", "NORA", "RL4VLA", "SimpleVLA-RL", "SmolVLA",
                "SpatialVLA", "UniVLA", "MCIL", "PaLI-X", "PaLM-E", "PaliGemma", "LLaVA"]

TRAIN = re.compile(r"\b(pre-?train\w*|co-?fine-?tun\w*|co-?train\w*|fine-?tun\w*|finetun\w*|LoRA|"
                   r"train(?:s|ed|ing)?)\b", re.I)
# Plain 'train/trained ... on/with', which names no role keyword: the role is 'training'. It is not an ontology
# term yet, so as_facts does not write these links; they stay in the finder's output for review.
PLAIN_TRAIN = re.compile(r"\btrain(?:s|ed|ing)?\b(?:\s+\S+){0,6}?\s+(?:on|with)\b", re.I)
# A sentence about an analysis or a study, not about how the model was built.
ANALYSIS = re.compile(r"\bto (demonstrate|show|study|investigate|analy[sz]e|verify|validate|examine)\b|"
                      r"\bwe (investigate|study|analy[sz]e|examine)\b", re.I)
OWN_CUE = re.compile(r"\b(we|our|ours)\b", re.I)
REFERENCE = re.compile(r"arXiv preprint|\bIn Proceedings\b|\bConference on\b|\bJournal of\b|https?://|"
                       r"^\s*\[\d+\]|\bpp\. ?\d", re.I)
NEGATION = re.compile(r"\b(not|no|none|without|never|instead of|rather than|exclud\w*|ablat\w*|remov\w*|denoted as|lacks?|lacking)\b", re.I)
EVALUATION = re.compile(r"\b(evaluat\w*|benchmark\w*|success rates?|outperform\w*|surpass\w*|state[- ]of[- ]the[- ]art|"
                        r"compar\w*|achiev\w*|attain\w*)\b", re.I)
NEAR = 120  # the role keyword must be this close to the dataset's name ...
# ... unless the sentence opens with 'we <train>', which states the role for every dataset it lists.
WE_TRAIN = re.compile(r"^\s*we\s+(?:\w+\s+){0,2}?(pre-?train\w*|co-?fine-?tun\w*|co-?train\w*|fine-?tun\w*)", re.I)
# When only 'we/our' points at the own model, the paper must be the one training it.
OUR_TRAINING = re.compile(r"\bwe\s+(?:\w+\s+){0,2}?(pre-?train|co-?fine-?tun|co-?train|fine-?tun|train)\w*|"
                          r"\bour\s+(?:\w+\s+){0,2}?(model|policy|policies|pretraining|pre-training|training)\b", re.I)
CAPTION = re.compile(r"^\s*(Fig\.?|Figure|Table|TABLE|Algorithm)\s*\d", re.I)
DATA_VERB = re.compile(r"\b(collect\w*|record\w*|gather\w*|generat\w*|teleoperat\w*|demonstrat\w*|pool\w*|"
                       r"aggregat\w*|consolidat\w*|combin\w*|compris\w*|consist\w*|contain\w*|crowd-?sourc\w*|"
                       r"annotat\w*|scripted)\b", re.I)


ROLE_WORD = re.compile(r"lora|co-?fine-?tun\w*|co-?train\w*|pre-?train\w*|fine-?tun\w*|finetun\w*", re.I)


def role_of(sentence: str, dataset: str, at: int | None = None) -> str | None:
    """The role a training sentence states, by fixed keywords; None if it states none. With at (the position of
    the dataset's name), the role keyword nearest before it decides, else the nearest after it."""
    s = sentence.lower()
    if at is not None:
        words = list(ROLE_WORD.finditer(s))
        before = [w for w in words if w.start() < at]
        pick = before[-1] if before else (words[0] if words else None)
        if pick is None:
            return None
        context = s
        s = pick.group(0)  # the chosen keyword alone decides the role; the sentence only adds web/cross-embodiment
        if s == "lora":
            return "lora-fine-tuning"
        if re.search(r"co-?fine-?tun|co-?train", s):
            web = dataset == "WebLI" or re.search(r"\b(web|internet|vision-language data|vqa)\b", context)
            return "web-data-co-fine-tuning" if web else "co-training"
        if re.search(r"pre-?train", s):
            cross = "cross-embodiment" in context or dataset == "Open X-Embodiment"
            return "cross-embodiment-pretraining" if cross else "pretraining"
        return "fine-tuning"
    if re.search(r"\blora\b", s):
        return "lora-fine-tuning"
    if re.search(r"co-?fine-?tun|co-?train", s):
        web = dataset == "WebLI" or re.search(r"\b(web|internet|vision-language data|vqa)\b", s)
        return "web-data-co-fine-tuning" if web else "co-training"
    if re.search(r"pre-?train", s):
        cross = "cross-embodiment" in s or dataset == "Open X-Embodiment"
        return "cross-embodiment-pretraining" if cross else "pretraining"
    if re.search(r"fine-?tun|finetun", s):
        return "fine-tuning"
    return None


def collection_of(sentence: str) -> list[str]:
    """The collection terms a sentence states, by fixed keywords; [] if it does not say how data was collected."""
    s = sentence.lower()
    if not DATA_VERB.search(s):
        return []
    terms = []
    teleop = re.search(r"teleoperat", s)
    sim = re.search(r"\bsimulat\w*|\bin simulation\b|\bsimulator\b", s)
    if teleop and sim:
        terms.append("simulated-teleoperation")
    elif teleop:
        terms.append("teleoperation")
    elif re.search(r"(collected|recorded|generated|gathered) in simulation|simulated (data|demonstrations|"
                   r"trajectories)", s):
        terms.append("simulated")
    if re.search(r"\bscripted\b", s):
        terms.append("scripted-policy")
    if re.search(r"procedurally generated|programmatically|automatically generated", s):
        terms.append("programmatically-generated")
    if re.search(r"crowd-?sourc|collected by (humans?|people|operators)|human operators|human teleoperat", s):
        terms.append("human-collected")
    if re.search(r"\bpooled\b|\b(pool|aggregat|consolidat|combin)\w* (of |together )?(\d+ |several |many |existing |"
                 r"individual |\w+ ){0,2}(robot )?datasets|collection of \d+", s):
        terms.append("cross-embodiment-pooling" if re.search(r"embodiment|robot (types|platforms)|\d+ robots", s)
                     else "pooled")
    return terms


def _spelling_pattern(spelling: str) -> re.Pattern:
    flags = 0 if (spelling.isupper() and len(spelling) <= 5) else re.I
    return re.compile(r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])", flags)


PATTERNS = [(title, _spelling_pattern(s)) for title, spellings in DATASETS.items() for s in spellings]


def datasets_in(sentence: str) -> list[tuple[str, int]]:
    """(dataset title, position) for each catalog dataset the sentence names."""
    found: dict[str, int] = {}
    for title, pat in PATTERNS:
        m = pat.search(sentence)
        if m and title not in found:
            found[title] = m.start()
    return sorted(found.items(), key=lambda x: x[1])


def _names_model(sentence: str, name: str) -> bool:
    return bool(re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", sentence, re.I))


# Dataset and benchmark papers have no own model; the finder only looks for how their own dataset was collected.
OWN_DATASET = {"2112.03227": "CALVIN", "2306.03310": "LIBERO", "2308.12952": "BridgeData V2", "2403.12945": "DROID"}


def own_models(pdf: Path, facts: list[Fact] | None = None) -> list[str]:
    """The paper's own models, from the library table only: a paper not in it (a dataset, benchmark or study paper)
    has none, so the finder links nothing for it."""
    return list(OWN.get(pdf.stem, []))


def _columns(page) -> list:
    """The page, or its two halves when it is set in two columns (almost no word crosses the middle)."""
    words = page.extract_words()
    mid = page.width / 2
    crossing = sum(1 for w in words if w["x0"] < mid - 2 and w["x1"] > mid + 2)
    if words and crossing / len(words) < 0.03:
        return [page.crop((0, 0, mid, page.height)), page.crop((mid, 0, page.width, page.height))]
    return [page]


def sentences(page) -> list[str]:
    """Body sentences of a page, column by column, with line-break hyphens joined."""
    out = []
    for part in _columns(page):
        text = part.extract_text(x_tolerance=1.5) or ""  # the default (3) runs tightly set words together
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # 'manipu-\nlation' -> 'manipulation'
        text = re.sub(r"\s*\n\s*", " ", text)
        for s in re.split(r"(?<=[.!?])(?:\d{1,2})?\s+(?=[A-Z(\[])", text):  # also after a footnote mark
            s = s.strip()
            if 30 <= len(s) <= 600:
                out.append(s)
    return out


def _locate(page, sentence: str) -> list | None:
    """The sentence's box on the page; None if find_quote does not find it or the box is too tall for one
    sentence (the same rule write_rows applies)."""
    boxes = find_quote(page, sentence)
    if boxes and boxes[0][3] - boxes[0][1] <= 150:
        return boxes[0]
    return None


def find(pdf: Path, facts: list[Fact]) -> dict:
    """Every training link and collection quote the rules accept, and every candidate they turned down."""
    models = own_models(pdf, facts)
    own_keys = {canonical(m)[0] for m in models}
    others = [m for m in KNOWN_MODELS if canonical(m)[0] not in own_keys]
    result = {"paper": pdf.stem, "own_models": models, "links": [], "collections": [], "rejected": [],
              "datasets_left_out": []}
    linked: set[str] = set()
    with pdfplumber.open(pdf) as doc:
        pages = [(n, p, sentences(p)) for n, p in enumerate(doc.pages, 1)]
        for n, page, sents in pages:
            for s in sents:
                if not TRAIN.search(s) or not datasets_in(s):
                    continue
                why, model = None, None
                if REFERENCE.search(s) or CAPTION.search(s):
                    why = "reference or caption"
                elif sum(c.isdigit() for c in s) > 0.3 * len(s):
                    why = "table row"
                elif not re.search(r"[.!?]$", s):
                    why = "not a complete sentence (a heading or a cut-off line)"
                elif m := NEGATION.search(s):
                    why = f"negation or ablation ('{m.group(0)}')"
                elif m := EVALUATION.search(s):
                    why = f"about evaluation or comparison ('{m.group(0)}')"
                elif s.rstrip().endswith("?"):
                    why = "a question"
                elif m := ANALYSIS.search(s):
                    why = f"about an analysis or study ('{m.group(0)}')"
                elif any(re.search(re.escape(o) + r"-[A-Za-z0-9]", s, re.I) for o in models):
                    why = "names a variant of the own model"
                else:
                    stripped = s
                    for m in models:
                        stripped = re.sub(re.escape(m), " ", stripped, flags=re.I)
                    named_own = [m for m in models if _names_model(s, m)]
                    named_other = [m for m in others if _names_model(stripped, m)]
                    if named_other:
                        why = f"names another model ({', '.join(named_other)})"
                    elif len(named_own) == 1:
                        model = named_own[0]
                    elif named_own:
                        why = f"names several own models {named_own}"
                    elif OWN_CUE.search(s) and len(models) == 1 and OUR_TRAINING.search(s):
                        model = models[0]
                    elif OWN_CUE.search(s) and len(models) == 1:
                        why = "'we/our' is not the subject of the training (the paper may be training something else)"
                    elif OWN_CUE.search(s):
                        why = f"'we/our' but the paper has {len(models)} own models {models}"
                    else:
                        why = "not about the paper's own model (no name, no we/our)"
                if why is None and _locate(page, s) is None:
                    why = "find_quote does not find it in one box on the page"
                if why:
                    result["rejected"].append({"page": n, "quote": s, "why": why})
                    continue
                for title, at in datasets_in(s):
                    near = [w for w in ROLE_WORD.finditer(s) if abs(w.start() - at) <= NEAR]
                    opener = WE_TRAIN.match(s)
                    plain = [w for w in PLAIN_TRAIN.finditer(s) if abs(w.start() - at) <= NEAR]
                    role = (role_of(s, title, at) if near else
                            role_of(opener.group(1) + " " + s, title, 0) if opener else
                            "training" if plain else None)
                    if role is None:
                        result["rejected"].append({"page": n, "quote": s,
                                                   "why": f"no role keyword within {NEAR} characters of {title}"})
                        continue
                    link = {"model": model, "dataset": title, "role": role, "page": n, "quote": s}
                    if link not in result["links"]:
                        result["links"].append(link)
                        linked.add(title)
        if pdf.stem in OWN_DATASET:
            linked.add(OWN_DATASET[pdf.stem])
        for title in sorted(linked):  # a collection quote for each linked dataset, if the paper has one
            got = None
            for n, page, sents in pages:
                for s in sents:
                    if (title not in [t for t, _ in datasets_in(s)] or REFERENCE.search(s) or CAPTION.search(s)
                            or EVALUATION.search(s) or NEGATION.search(s)):
                        continue
                    terms = collection_of(s)
                    if terms and _locate(page, s) is not None:
                        got = {"dataset": title, "collection": terms, "page": n, "quote": s}
                        break
                if got:
                    break
            if got:
                result["collections"].append(got)
            else:
                result["datasets_left_out"].append({
                    "dataset": title, "why": "no sentence naming it says how its data was collected; the link "
                                             "resolves only if another paper wrote the dataset row"})
    return result


# The finder's plain "trained on" links have role "training", which is not an ontology role term. The approved
# mapping: a large Open X-Embodiment corpus is cross-embodiment pretraining; a quote that says co-fine-tuning or
# co-training is co-training; training from scratch on a large corpus (listed here) is pretraining; anything else
# starts from a checkpoint and is fine-tuning.
FROM_SCRATCH = {("2501.09747", "DROID")}


def training_role(paper: str, dataset: str, quote: str) -> str:
    if canonical(dataset)[0] == "open-x-embodiment":
        return "cross-embodiment-pretraining"
    if re.search(r"co-?fine-?tun|co-?train", quote, re.I):
        return "co-training"
    if (paper, dataset) in FROM_SCRATCH:
        return "pretraining"
    return "fine-tuning"


def as_facts(path: Path) -> list[Fact]:
    """The finder's links and collection quotes as extra facts for write_rows: a model fact with trained_on and
    role per link, a dataset fact with collection per collection quote. A "training" role is mapped first."""
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    out = []
    for l in data.get("links", []):
        role = training_role(data.get("paper", ""), l["dataset"], l["quote"]) if l["role"] == "training" else l["role"]
        if role in ROLE:
            out.append(Fact(quote=l["quote"], page=l["page"], entity=l["model"], kind="model",
                            sentence=f"{l['model']} is trained on {l['dataset']} ({role}).",
                            trained_on=l["dataset"], role=role))
    for c in data.get("collections", []):
        cols = [x for x in c["collection"] if x in COLLECTION]
        if cols:
            out.append(Fact(quote=c["quote"], page=c["page"], entity=c["dataset"], kind="dataset",
                            sentence=f"{c['dataset']} data: {', '.join(cols)}.", collection=cols))
    return out


MANUAL = Path(__file__).resolve().parents[1] / "scripts" / "training_manual.json"


class ManualQuoteError(ValueError):
    """A reviewed training link whose quote is not verbatim on its stated page."""


def _page_texts(page) -> list[str]:
    norm = lambda t: re.sub(r"\s+", " ", t).strip()
    return [norm(" ".join(sentences(page))), norm(page.extract_text(x_tolerance=1.5) or ""),
            norm(page.extract_text() or "")]


SEED = Path(__file__).resolve().parents[1] / "scripts" / "dataset_seed.json"


def seed_datasets(pdf: Path, path: Path = SEED) -> list[Fact]:
    """The reviewed dataset rows of this paper, as dataset facts with their collection terms. Each quote must appear
    verbatim on its stated page (whitespace aside) and each term must be a collection term, or this raises."""
    if not path.exists():
        return []
    rows = [r for r in json.loads(path.read_text()) if r["paper"] == Path(pdf).stem]
    if not rows:
        return []
    out, bad = [], []
    with pdfplumber.open(pdf) as doc:
        for r in rows:
            wrong = [c for c in r["collection"] if c not in COLLECTION]
            if not r["collection"] or wrong:
                bad.append(f"p{r['page']} {r['dataset']}: collection {r['collection']} needs collection terms")
                continue
            if not 1 <= r["page"] <= len(doc.pages):
                bad.append(f"p{r['page']} {r['dataset']}: no such page")
                continue
            q = re.sub(r"\s+", " ", r["quote"]).strip()
            if not any(q in t for t in _page_texts(doc.pages[r["page"] - 1])):
                bad.append(f"p{r['page']} {r['dataset']}: quote not verbatim on the page: {q!r}")
                continue
            out.append(Fact(quote=r["quote"], page=r["page"], entity=r["dataset"], kind="dataset",
                            sentence=f"{r['dataset']} was collected by {', '.join(r['collection'])}.",
                            collection=r["collection"]))
    if bad:
        raise ManualQuoteError(f"{path.name}: {len(bad)} seed dataset row(s) of {Path(pdf).stem} fail:\n  "
                               + "\n  ".join(bad))
    return out


def manual_facts(pdf: Path, path: Path = MANUAL) -> list[Fact]:
    """The hand-reviewed training links for this paper, as model facts. Each quote must appear verbatim on its
    stated page (whitespace aside), or this raises: a reviewed link is never written on a quote that moved."""
    if not path.exists():
        return []
    rows = [r for r in json.loads(path.read_text()) if r["paper"] == Path(pdf).stem]
    if not rows:
        return []
    out, bad = [], []
    with pdfplumber.open(pdf) as doc:
        for r in rows:
            if r["role"] not in ROLE:
                bad.append(f"p{r['page']} {r['model']} -> {r['dataset']}: role {r['role']!r} is not a role term")
                continue
            if not 1 <= r["page"] <= len(doc.pages):
                bad.append(f"p{r['page']} {r['model']} -> {r['dataset']}: no such page")
                continue
            q = re.sub(r"\s+", " ", r["quote"]).strip()
            if not any(q in t for t in _page_texts(doc.pages[r["page"] - 1])):
                bad.append(f"p{r['page']} {r['model']} -> {r['dataset']}: quote not verbatim on the page: {q!r}")
                continue
            out.append(Fact(quote=r["quote"], page=r["page"], entity=r["model"], kind="model",
                            sentence=f"{r['model']} is trained on {r['dataset']} ({r['role']}).",
                            trained_on=r["dataset"], role=r["role"]))
    if bad:
        raise ManualQuoteError(f"{path.name}: {len(bad)} reviewed link(s) of {Path(pdf).stem} fail:\n  "
                               + "\n  ".join(bad))
    return out
