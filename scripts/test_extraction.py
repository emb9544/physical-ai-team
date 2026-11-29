
from pathlib import Path
import os
import tomllib

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from kdb_tools.agent import pdf_chunks

from kdbagent.ingest import make_agent, extract
from kdbagent.evaluation import evaluate_facts


# Step 1: Read the project configuration
config = tomllib.loads(Path("kdb.toml").read_text())

# Step 2: Get your API key from the terminal
api_key = os.environ[config["api_key_env"]]

# Step 3: Connect to the chosen AI model
model = OpenAIChatModel(
    config["model"],
    provider=OpenAIProvider(
        base_url=config["base_url"],
        api_key=api_key
    )
)

# Step 4: Create the ingestion agent
agent = make_agent(model, root=Path("kdb"))

# Step 5: Choose one research paper
pdf = Path("kdb/papers/2112.03227.pdf")

# Step 6: Read the first page
chunk, prompt = next(iter(pdf_chunks(pdf, 1)))

# Step 7: Ask the agent to extract facts
result = extract(agent, pdf, chunk.pages, prompt)

# Step 8: Display the extracted facts
print("Pages analyzed:", chunk.pages)
print("Facts extracted:", len(result.facts))

for fact in result.facts:
    print(fact.model_dump_json(indent=2))


# Step 9: Evaluate the extracted facts
reviews = evaluate_facts(chunk, result.facts)

print("\nEXTRACTION QUALITY REPORT")

for number, review in enumerate(reviews, start=1):
    print(f"\nFact {number}: {review.entity}")
    print("Page:", review.page)
    print("Quote found:", review.quote_on_page)
    print("Sentence format:", review.sentence_format_ok)


# Step 10: Calculate the results
passed = sum(
    review.quote_on_page and review.sentence_format_ok
    for review in reviews
)

total = len(reviews)

print("\nSUMMARY")
print("Total facts:", total)
print("Facts passing both checks:", passed)
print("Facts needing review:", total - passed)
