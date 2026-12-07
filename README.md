# Physical AI kDB: a grounded knowledge base for Vision-Language-Action papers

Team: Elina Mangal, Edilia Bueno

- Program repository: https://github.com/emb9544/physical-ai-team
- kDB repository (the `kdb/` git submodule): https://github.com/emb9544/physical-ai-team-kdb

A Pydantic AI agent (`kdb`) reads 30 VLA papers and compiles them into a
Knowledge DB with two parts:

- **OKF pages**: markdown in `kdb/`, a git submodule with its own repository
  (papers, ontology, annotated PDFs with highlighted evidence).
- **Instances**: rows in a local DuckLake lake (`papers`, `models`, `datasets`,
  `trained_on`, `results`, `analyses`, `computations`, `contested`).

Every claim carries checkable evidence: a verbatim quote or value, the page,
a bounding box, and a highlight in `kdb/annotated/<arXiv id>.pdf`. The bundle
passes `okf-validate` and `okf-ground` with 0 errors and 0 warnings.

**Built with** Python, Pydantic AI, an OpenRouter model (set in `kdb.toml`),
DuckLake, OKF and pytest. Extracted quotes are checked against their PDF
pages, and repeated facts are merged into one row.

## Demo video

TODO-FILL-IN demo video link (Google Drive, anyone with the link can view)

## Submission 1

Corpus: the 30 papers in `kdb/papers/`. The held-out paper LIBERO-Plus
(2510.13626) is **not** ingested, and no row cites it.

- Lake snapshot: **190**
- Export: `team-ai-01-190/` (made with `uv run kdb export`): the catalog, a
  manifest with the sha256 of each of its 61 files, and the 60 media files. All
  rows are inlined in the catalog, so the export has no Parquet files.
- Google Drive folder with the export: https://drive.google.com/drive/folders/1T9XxP1wcR9eJO0pwrPZHRB0VDPGxbtC1?usp=drive_link
- Final counts at snapshot 190: papers 30, models 69, datasets 24,
  trained_on 46, results 14, analyses 0, computations 0, contested 0;
  media 60.

## Submission 2 (LIBERO-Plus)

Findings report: [findings-report.md](findings-report.md).

- Lake snapshot: **203** (from 190)
- Export: `team-ai-01-203/` (made with `uv run kdb export`)
- `okf-validate` 0 errors, 0 warnings; `okf-ground` 0 errors, 0 warnings;
  `okf-diff --snapshots 190 203` 0 errors, 18 warnings, each change credited to
  a logged action
- Final counts at snapshot 203: papers 31, models 67, datasets 25,
  trained_on 47, results 13, analyses 0, computations 0, contested 1; media 63.

| | Submission 1 | Submission 2 |
|---|---|---|
| Lake snapshot | 190 | 203 |
| kDB repository (`kdb/`) | `9cafb8a` | `cae7176` |
| Program repository | `2a0350b` | the commit that adds this section |

**How the lake changed, in order.**

1. **One `kdb ingest` of LIBERO-Plus** (snapshot 197): the paper, its model
   OpenVLA-OFT_m+PT (Table 2 "Ours (+PT)") and its generalized training dataset
   with the trained_on link, the one result stated in a sentence (79.6 overall
   on LIBERO-Plus), and new evidence on OpenVLA and OpenVLA-OFT.
2. **Corrections to Submission 1** (snapshot 200), found while reading the
   paper, as logged actions (`scripts/sub2_corrections.py corrections`):
   DeleteObjects on two real-robot results mislabelled as LIBERO/SIMPLER
   (Dita 63.8, SpatialVLA 72.7) and on three generic category rows extracted as
   models (`vla`, `vlas`, `vla-models`); UpsertObjects setting NORA 87.9's task
   to manipulation (it is the four-suite average). The facts cache and
   `DROP_FACTS`/`RESULT_FIXES` in `kdbagent/ingest.py` carry the same
   corrections, so a rebuild does not bring the rows back.
3. **A second `kdb ingest`, of the OpenVLA-OFT paper 2502.19645** (snapshot
   202), not of LIBERO-Plus: it adds one reviewed evidence entry
   (`scripts/manual_evidence.json`, p23, FiLM and language following) and its
   highlight, so a contested row can point at it. LIBERO-Plus itself was
   ingested once.
4. **One contested row** (snapshot 203,
   `scripts/sub2_corrections.py contested`): the OpenVLA-OFT p23 claim,
   disputed by LIBERO-Plus p5 (success unchanged without valid language) and p6
   (near zero with replaced targets), all on `models/openvla-oft`.

**No numeric contest.** Every number LIBERO-Plus reports under the original
LIBERO conditions agrees with the lake. Its perturbed scores are different
conditions, so they are not recorded as contested.

## Setup

```bash
uv sync
export OPENROUTER_API_KEY=...        # never commit this
```

`kdb.toml` sets the model (an OpenRouter model) and the lake location; the key
is read from the environment variable it names. The lake and `history.sqlite`
live next to it. We tested `kdb ask` with `openai/gpt-4o-mini`; the results
pass (`scripts/results_pass.py`) uses `openai/gpt-4.1-mini`.

## Commands

```bash
uv run kdb ingest kdb/papers/<arXiv id>.pdf     # compile one paper into the kDB
uv run kdb ask "How was the CALVIN dataset collected?"
uv run kdb ask --show "..."                     # also show the evidence used
uv run kdb ask --save "..."                     # save the answer as an analysis
uv run kdb history                              # every question, model, tokens, snapshot, citations
uv run kdb history --paper <arXiv id>           # only questions that cited this paper
uv run kdb export <folder>                      # lake export for submission
uv run okf-validate --lake-config kdb.toml kdb
uv run okf-ground --lake-config kdb.toml kdb
```

`ask` answers only from the kDB and cites its evidence. A question the kDB
cannot support is refused. Every claim of an answer is checked before it is
returned: the cited row and evidence entries exist, at most two entries are
cited, every number in the claim is in a cited quote (76,000 and 76k count as
the same number), a claim that a model was trained on a named dataset cites the
`trained_on` row, and each cited quote shares at least two content words or a
number with the claim. A failing claim goes back to the model; on the last
retry it is dropped and the answer says how many claims were dropped. If none
is left, the question is refused.

## How the kDB is built

1. **Extraction.** Each PDF is split into 3-page chunks. A model extracts
   typed facts (model, dataset, training link, result) with a verbatim quote
   and page. Chunks are cached in `facts-cache/`, so ingest is repeatable
   without model calls.
2. **Grounding.** Every quote must be found on its page (`find_quote`),
   outside the reference list. Facts quoted from reference lists are skipped.
   Highlights are written to the annotated PDF.
3. **Entities.** One entity per name. Spellings that match after lower-casing
   and removing punctuation merge into one row (e.g. `GR00T N1` / `GR00TN1`),
   and π is written "pi" in keys. A model's evidence accumulates across papers.
4. **Training links (`trained_on`).** A rule-based finder (no model calls) reads
   sentences that say a model was trained on a dataset and requires the
   sentence to name the dataset. Links the finder cannot reach were reviewed by
   hand and recorded in `scripts/training_manual.json`; each quote is
   re-checked verbatim against its page at write time.
5. **Dataset rows.** A dataset needs a `collection` method. Collection methods
   come from the papers' own sentences; datasets not covered by extraction were
   added from 16 reviewed quotes in `scripts/dataset_seed.json`.
6. **Results.** A second, results-only pass (`scripts/results_pass.py`) targets
   numbers reported on CALVIN, LIBERO and SIMPLER. Each row has benchmark,
   suite, task, embodiment and trials as ontology Terms or values, plus a
   verbatim quote that names the model and states the score (not an
   improvement). A result whose robot does not run on the benchmark is skipped.

## Known limitations

- **Results coverage is narrow by design.** The course ontology has benchmark
  Terms only for CALVIN, LIBERO (and its suites), LIBERO-Plus and SIMPLER, and a
  result row requires a benchmark. Real-robot results (RT-1, RT-2, π0, ACT,
  Diffusion Policy) cannot be rows.
- **Table-only numbers are not included.** A table row cannot be grounded by a
  single verbatim quote, so only numbers stated in sentences or captions are
  recorded.
- **27 `trained_on` links are missing** (from the last ingest pass):
  - *No dataset row* (22): the papers do not state how these datasets were
    collected, so no dataset row can be created with evidence.
    GR00T N1 → AgiBot World, GR00T post-training data, Language-Table;
    π0 → π0 data, π0 post-training data;
    π0.5 → cross-embodiment laboratory data, mobile manipulator data,
    multi-environment data, web data;
    RDT-1B → Mobile ALOHA, RH20T, RoboSet;
    RT-2 → Language-Table, WebLI;
    SimpleVLA-RL → RoboTwin 1.0, RoboTwin 2.0;
    SmolVLA → Meta-World, SO-100 datasets;
    SpatialVLA → RH20T;
    TinyVLA → LLaVA vision-language data, Meta-World;
    UniVLA → GNM.
  - *The quote does not name the dataset* (5): ACT → human data;
    OpenVLA-OFT → Open X-Embodiment; RT-2-X → BridgeData V2;
    RT-X → Open X-Embodiment; UniVLA → an unnamed dataset ("N/A").
- **Approximate roles.** For models trained from scratch (ACT, Diffusion
  Policy, RT-1, π0-FAST on DROID) the role is the closest allowed term
  (`pretraining`); the ontology has no "training" role.
- **Manual curation.** A few wrong extractions were removed by hand (listed in
  `DROP_FACTS` in `kdbagent/ingest.py`), and title spellings for 11 papers are
  set in `TITLE_OVERRIDE`.
- **`ask` checks are deterministic, not semantic.** The relevance check
  counts shared words; it cannot tell whether a quote means what the sentence
  says. `trained_on` rows are exempt from it, because ingest already required
  their quotes to name the dataset, and a few of those quotes are weak (they
  name the dataset without saying the model was trained on it).
- **`ask` cost varies.** With `openai/gpt-4o-mini`, the same question can take
  3 or 49 model requests, because the model sometimes re-reads the same rows;
  the run stops at 50 requests.

## Layout

```
kdb/                  OKF bundle (git submodule): papers/, ontology/, annotated/
kdbagent/             agent code: ingest.py, ask.py, cli.py, history.py, training.py
scripts/              training_manual.json, dataset_seed.json, results_pass.py
tests/                unit tests
```

---

The sections below are the course starter's README, kept as it was.

# Starter for your kDB agent

Copy this directory into your own project repository to start your agent. It holds the plumbing
that every solution needs, so you can spend your time on reading papers well.

```bash
cp -r starter/ ../my-kdb-agent && cd ../my-kdb-agent
cp kdb.toml.example kdb.toml     # point it at your model server
uv sync
uv run pytest                    # no model server: a scripted model stands in for it
uv run kdb lake init --team team-7
uv run okf-seed kdb              # the term ontologies; needs the ten papers listed below
uv run kdb ingest kdb/papers/2406.09246.pdf
```

The first test run downloads the DuckLake extension for DuckDB, so it needs the network once.

Use your team id in place of `team-7`, or your own id if you work alone. It goes into the IRI of every row you
write, so use lowercase letters, digits and hyphens.

`okf-seed` defines each term with a sentence it quotes from a library paper, so it needs these ten
papers in `kdb/papers/`, each saved as `<arxiv-id>.pdf` at the version the project page links:
2112.03227, 2306.03310, 2307.15818, 2308.12952, 2310.08864, 2405.05941, 2405.12213, 2410.24164,
2502.19645 and 2510.13626. The last one is the paper you ingest last. The seed quotes it, but no
row may cite it before Submission 2. The project page lists the papers by name.

## Where things live

Your kDB holds types. These are the classes, their properties and the ontology terms, written as
pages in `kdb/`. Your lake holds everything else. Each paper, model, dataset, training link and
result is a row in a table, and each PDF is a file in the lake's media table. A row cites its
evidence as a MediaRef: the sha256 of the PDF, the page, the bbox and the quote.

Every change goes through a typed action, and each action is logged in the lake. `RegisterMedia`
adds a file. `UpsertObjects` writes rows. `okf-validate` reports a page that changed outside an
action, and `okf-diff --snapshots` reports a row that changed outside one.

## Setting up the lake

`kdb lake init --team <team>` makes a lake you can use at once. It adds a `[lake]` table to
`kdb.toml`, with a catalog file in `lake/` and a data folder next to it. It writes `compose.yml`
for RustFS. It creates the action log and the media table, seeds the core and VLA ontologies, and
binds each VLA class to its table. Running it again changes nothing that is already in place.

Paths in `kdb.toml` are relative to the folder that holds it. `kdb` finds `kdb.toml` in the
current folder or a folder above it, so you can run it from anywhere in your project.
`okf-validate` and `okf-ground` search from the bundle you name instead: they use the `kdb.toml`
in that folder or the nearest folder above it, wherever you run them.

The local lake needs nothing else, and the tests use it. If you want S3 storage, you can run
RustFS in Docker on your own machine instead. Choose this before your first `lake init`, as
`kdb.toml.example` explains. The first `lake init` writes `compose.yml` and then stops, because
RustFS is not running yet. Start it with `docker compose up -d`, create the bucket that `data_path`
names, and run `lake init` again. The RustFS key and secret come from the environment variables
that `kdb.toml` names in `key_env` and `secret_env`. `compose.yml` uses local defaults when they are not
set, and it opens its ports only on your own machine. Never run `docker compose down -v`, because
it deletes the volume that holds your data.

You never need a cloud credential. Nothing in this starter reads one.

## The model server

`kdb_tools.config` reads the server's `base_url`, the model name and its context size from
`kdb.toml`. It builds a Pydantic AI model for any OpenAI-compatible server, either a local one or
OpenRouter. For OpenRouter, set `api_key_env` to the name of the environment variable that holds
your key, such as `OPENROUTER_API_KEY`. A key written in `kdb.toml` is refused, so it cannot end up
in a commit. Use a free model or set a credit limit on the key.

`reasoning_effort = "none"` stops a model such as Gemma 4 from writing hidden reasoning before
every answer, which makes each answer several times faster. Remove it for a model where reasoning
helps. We grade your agent against our own server by changing this file, so keep every server
setting in it.

`kdb_tools.guard` refuses a prompt that would not fit the context. A server that receives a
longer prompt cuts it without an error, and the model then answers from what is left.

## What the starter does

`kdbagent/ingest.py` registers the PDF with `RegisterMedia`. It then reads the paper three pages
at a time with the kdb-tools extraction agent and collects your typed facts. A `Fact` is a
`kdb_tools.agent.Quote`, so the agent looks up every quote on the page the model named. It sends
the ones it cannot find back to the model to fix. The agent also has the kdb-tools tools
`find_quote`, `find_value`, `find_cell` and `check_pages`, so the model can look a quote up before
it answers. After `write_rows`, ingest runs `okf-validate` and `okf-ground` on the rows it wrote
and on nothing else, so an error that an earlier ingest left does not fail this one.

`kdbagent/ask.py` builds an agent that reads rows with three tools: `list_classes`,
`query_objects` and `get_object`. Each claim in its answer names a row and the entries of that
row's evidence that support it. The validator sends back a claim whose row or evidence entry does
not exist. The ask agent has no action tools, so it cannot change the lake.

`kdbagent/lake.py` holds `lake init` and `open_context`, which gives every command the Context
that actions run in.

`kdbagent/cli.py` is the `kdb` command, with `lake init`, `ingest`, `ask`, `export` and `history`.

## What is yours

`write_rows` turns the facts into rows, and it raises `NotImplementedError` until you write it.
Write each row with `UpsertObjects`. Call `dry_run` first to see the rows it would write and what
it refuses, then `submit` that plan. Every Result states its conditions as ontology terms. Every
row cites its evidence with a bbox from `kdb_tools.locate.find_quote`. Highlight each quote with
`kdb_tools.annotate.highlight` and register the highlighted copy with `RegisterMedia`, giving
`annotates` the sha256 of the paper. A highlight passes when any registered annotated copy
has it, so register the copy again each time you add highlights. One entity gets one row, and its aliases go on that row.
Contested claims are rows too. The instructions and the chunking are yours to improve.

For `ask`, `query_objects` compares columns with plain equality and returns at most 50 rows unless
you ask for more. Add tools that search: by condition term, by benchmark, or with SQL over the
tables. Printing the citations, `--show`, `--save` and the SQLite history are yours too. `kdb
history` says so until you write them.

## Submitting

`kdb export <folder>` writes your lake into a folder: the catalog file, the data files, every media
file and a manifest with the sha256 of each. Export into your team's shared Google Drive folder.
The course restores it with `okf-restore`, which checks every hash before it reads anything.
Export the lake at the commit of your kDB that you submit.

The project page lists everything the kDB and the program must do, and how they are graded.
