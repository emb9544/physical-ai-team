
from pathlib import Path
import os
import tomllib
import csv

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from kdb_tools.agent import pdf_chunks

from kdbagent.ingest import make_agent, extract
from kdbagent.evaluation import evaluate_facts


# 1. Read our AI configuration
config = tomllib.loads(Path("kdb.toml").read_text())

api_key = os.environ[config["api_key_env"]]

model = OpenAIChatModel(
    config["model"],
    provider=OpenAIProvider(
        base_url=config["base_url"],
        api_key=api_key
    )
)

agent = make_agent(model, root=Path("kdb"))


# 2. Choose three research papers
papers = sorted(Path("kdb/papers").glob("*.pdf"))

# Keep the held-out paper out of our evaluation
papers = [
    pdf for pdf in papers
    if pdf.stem != "2510.13626"
]

selected_papers = papers[:3]

if len(selected_papers) < 3:
    raise ValueError("At least 3 training PDFs are required.")


# 3. Evaluate the first page of each paper
results = []

for pdf in selected_papers:
    print(f"\nEvaluating: {pdf.name}")

    chunk, prompt = next(iter(pdf_chunks(pdf, 1)))

    extracted = extract(agent, pdf, chunk.pages, prompt)

    reviews = evaluate_facts(chunk, extracted.facts)


# Show which extracted facts need review
    for fact, review in zip(extracted.facts, reviews):
        if not (review.quote_on_page and review.sentence_format_ok):
            print("\nFACT NEEDING REVIEW")
            print("Entity:", fact.entity)
            print("Quote:", fact.quote)
            print("Quote found:", review.quote_on_page)
            print("Sentence format:", review.sentence_format_ok)


    total = len(reviews)

    passed = sum(
        review.quote_on_page and review.sentence_format_ok
        for review in reviews
    )

    print("Facts extracted:", total)
    print("Facts passing both checks:", passed)

    results.append({
        "paper": pdf.name,
        "facts_extracted": total,
        "facts_passing_checks": passed,
        "facts_needing_review": total - passed,
    })


# 4. Save our evaluation report
Path("reports").mkdir(exist_ok=True)

with open(
    "reports/extraction_quality.csv",
    "w",
    newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "paper",
            "facts_extracted",
            "facts_passing_checks",
            "facts_needing_review",
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nEvaluation report saved!")
print("Location: reports/extraction_quality.csv")
