"""Count how the translators wrote the review-text filters in results/eval.json (the Q3 evaluation).

Looks at every leaf / Compute query of the 8 text questions that filters review text
(MongoDB leaves other than "List every review", and SQL sub-queries that mention reviews)
and checks whether it is a keyword match ($regex, $text or LIKE).

Run from the project root:  python -m polystore.count_keyword_filters
"""
import json
import re

from config import RESULTS_DIR

data = json.loads((RESULTS_DIR / "eval.json").read_text())
total = keyword = 0
for q in data["questions"]:
    if not q["semantic"]:
        continue
    for t in q["trees"]:
        for run in t["runs"]:
            has_compute = any(s["step"] == "compute" for s in run["trace"])
            for step in run["trace"]:
                if step["step"] not in ("leaf", "compute") or not step.get("query"):
                    continue
                if step["engine"] == "duckdb" and "review" not in step["nl"].lower():
                    continue  # products-only SQL, no text filter
                if step["engine"] == "mongodb" and step["nl"].startswith("List every review"):
                    continue  # Compute tree D's input leaf, no filter asked
                if step["engine"] == "mongodb" and step["step"] == "leaf" and has_compute:
                    continue  # input of a Compute node: the Compute step does the filtering
                query = step["query"] if isinstance(step["query"], str) else json.dumps(step["query"])
                total += 1
                keyword += bool(re.search(r"\$regex|\$text|\bLIKE\b", query, re.I))
print(f"{keyword} of {total} review-text queries are keyword matches")
