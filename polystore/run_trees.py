"""Run two execution trees for the same cross-engine question and score each against the gold answer.

q: Which blue products under $100 have a review that complains about battery life?

Tree A (bind join):          Combine(reviews, Binding(product_id from reviews -> products leaf))
Tree B (independent leaves): Combine(reviews leaf, products leaf)

Run from the project root:  python -m polystore.run_trees
"""
import json
import time
from pathlib import Path

from config import OPENAI_MODEL, RESULTS_DIR, require_openai_key
from polystore.translators import make_translators
from polystore.tree import Binding, Combine, Executor, Leaf

QUESTION = "Which blue products under $100 have a review that complains about battery life?"
REVIEWS_NL = "Find the reviews that complain about battery life. Return review_id, product_id and text for each."

# hand-labelled: complaints are R1, R5, R6; blue and under $100 are A and D
GOLD = {("A", "R1"), ("D", "R5")}


def tree_a():
    reviews = Leaf("mongodb", REVIEWS_NL)
    products = Leaf("duckdb", "Which products with product_id in ({values}) are blue and cost less than 100? "
                              "Return product_id, name, color and price.")
    return Combine("product_id", reviews, Binding("product_id", reviews, products))


def tree_b():
    reviews = Leaf("mongodb", REVIEWS_NL)
    products = Leaf("duckdb", "Which products are blue and cost less than 100? Return product_id, name, color and price.")
    return Combine("product_id", reviews, products)


def print_trace(trace):
    for t in trace:
        if t["step"] == "leaf":
            print(f"  Leaf[{t['engine']}] {t['nl']}")
            print(f"      query: {t['query']}")
            print(f"      rows:  {t['rows'] if not t['error'] else t['error']}")
        elif t["step"] == "binding":
            print(f"  Binding {t['key']} = {t['values']}")
        else:
            print(f"  Combine on {t['key']}: {t['left']} x {t['right']} rows -> {t['joined']} joined")


def run_tree(name, tree, translators):
    executor = Executor(translators)
    start = time.time()
    try:
        rows, error = executor.run(tree), None
    except RuntimeError as e:
        rows, error = [], str(e)
    seconds = round(time.time() - start, 1)

    answer = {(r.get("product_id"), r.get("review_id")) for r in rows}
    leaves = [t for t in executor.trace if t["step"] == "leaf"]
    record = {
        "tree": name,
        "trace": executor.trace,
        "answer": sorted(answer),
        "gold": sorted(GOLD),
        "correct": answer == GOLD,
        "error": error,
        "seconds": seconds,
        "llm_calls": sum(t["llm_calls"] for t in leaves),
        "tokens": sum(t["tokens"] for t in leaves),
    }

    print(f"== {name}")
    print_trace(executor.trace)
    for r in rows:
        print(f"  -> {r.get('product_id')} {r.get('name')} ({r.get('color')}, ${r.get('price')}): {r.get('text')}")
    print(f"  answer {record['answer']}  gold {record['gold']}  correct: {record['correct']}")
    print(f"  {record['llm_calls']} LLM calls, {record['tokens']} tokens, {seconds}s (sequential)\n")
    return record


def main():
    require_openai_key()
    translators = make_translators()
    print(f"q: {QUESTION}\nmodel {OPENAI_MODEL}\n")
    records = [run_tree("Tree A (bind join)", tree_a(), translators),
               run_tree("Tree B (independent leaves)", tree_b(), translators)]

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "polystore_trees.json"
    out.write_text(json.dumps({"question": QUESTION, "runs": records}, indent=2, default=str))
    print(f"Details: {out.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
