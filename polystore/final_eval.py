"""Final-presentation experiments: semantic leaves and single-LLM baselines.

Same 10 questions, gold answers, model (gpt-4.1, temperature 0) and scoring as evaluate.py.

Semantic leaves (the translators stay unmodified):
  A-sem  like hand tree A, but the MongoDB leaf is followed by a Check: one LLM call reads the
         returned reviews and keeps those that meet the review condition by meaning, not keyword
  B-sem  like hand tree B, with the same Check after the MongoDB leaf
  The MongoDB leaf asks the Text-to-MQL translator for every review (30 docs here); at scale it
  would be a cheaper pre-filter such as vector search, which is future work.

Baselines (no decomposition):
  one-shot   one LLM call sees both schemas and the full question and writes one SQL query and
             one MongoDB find filter itself; we run both and join on product_id
  in-context one LLM call sees all 16 products and 30 reviews and answers directly; only possible
             because the data is tiny, so it is a reference point, not a method

Run from the project root (results -> results/final_eval.json):
  python -m polystore.final_eval
  python -m polystore.final_eval --only Q1 --repeats 1
  python -m polystore.final_eval --summary
"""
import argparse
import json
import re
import time
from dataclasses import dataclass

import duckdb
from openai import OpenAI
from pymongo import MongoClient

from config import MONGO_URI, OPENAI_MODEL, POLY_DUCKDB_PATH, POLY_MONGO_DB, RESULTS_DIR, require_openai_key
from polystore.hand_trees import KEY, RET_P, RET_R
from polystore.init_polystore import PRODUCTS, REVIEWS
from polystore.questions import QUESTIONS
from polystore.tree import Binding, Combine, Executor, Leaf, LeafFailed

OUT = RESULTS_DIR / "final_eval.json"
client = OpenAI(max_retries=8)


def chat_json(system, user):
    r = client.chat.completions.create(
        model=OPENAI_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return json.loads(r.choices[0].message.content), r.usage.total_tokens


# ---------- semantic leaf: Check node ----------

@dataclass(eq=False)
class Check:
    cond: str
    source: object
    engine: str = "check"


CHECK_SYSTEM = """You read product reviews and decide, by meaning, which ones satisfy a condition.
Judge what the review says, not whether it contains particular words. Use the stars field when the
condition mentions stars. Answer as JSON: {"review_ids": ["R..", ...]} (empty list if none)."""


class SemExecutor(Executor):
    def run(self, node):
        if isinstance(node, Check):
            if node in self.done:
                return self.done[node]
            rows = self.run(node.source)
            start = time.time()
            docs = [{"review_id": r.get("review_id"), "stars": r.get("stars"), "text": r.get("text")} for r in rows]
            try:
                out, tokens = chat_json(CHECK_SYSTEM, f"Condition: the review should {node.cond}.\n\nReviews:\n"
                                        + json.dumps(docs, ensure_ascii=False))
                keep = {str(x) for x in out.get("review_ids", [])}
                error = None
            except Exception as e:
                keep, tokens, error = set(), 0, f"{type(e).__name__}: {e}"
            result = [r for r in rows if str(r.get("review_id")) in keep]
            self._log({"step": "check", "engine": "check", "nl": node.cond, "kept": sorted(keep), "in": len(rows),
                       "seconds": round(time.time() - start, 1), "llm_calls": 1, "tokens": tokens, "error": error})
            if error:
                raise LeafFailed(f"check failed: {error}")
            self.done[node] = result
            return result
        return super().run(node)


def all_reviews():
    return Leaf("mongodb", f"List every review. {RET_R}")


def tree_a_sem(q):
    reviews = Check(q["doc_cond"], all_reviews())
    products = Leaf("duckdb", f"Which products with product_id in ({{values}}) {q['sql_cond']}? {RET_P}")
    return Combine(KEY, reviews, Binding(KEY, reviews, products))


def tree_b_sem(q):
    reviews = Check(q["doc_cond"], all_reviews())
    products = Leaf("duckdb", f"Which products {q['sql_cond']}? {RET_P}")
    return Combine(KEY, reviews, products)


SEM_TREES = {"A-sem": tree_a_sem, "B-sem": tree_b_sem}


# ---------- baselines ----------

SCHEMAS = """- DuckDB (SQL): table products(product_id VARCHAR PRIMARY KEY, name VARCHAR, color VARCHAR, price DOUBLE)
- MongoDB: collection reviews {review_id: string, product_id: string, stars: int 1-5, text: string}
  reviews.product_id references products.product_id. The two databases cannot query each other."""

ONESHOT_SYSTEM = f"""You answer questions over two databases:
{SCHEMAS}
Write one DuckDB SQL query over products and one MongoDB find filter over reviews. We run both and
join the results on product_id. The answer is every (product_id, review_id) pair that matches.
Answer as JSON: {{"sql": "SELECT product_id ... FROM products ...", "mongo_filter": {{...}}}}"""

INCONTEXT_SYSTEM = """You answer a question over the data below. Products and reviews join on product_id.
Judge review conditions by meaning. Answer as JSON: {"pairs": [["<product_id>", "<review_id>"], ...]}"""


def score(answer, gold):
    gold = {tuple(g) for g in gold}
    return {
        "answer": sorted(answer), "correct": answer == gold,
        "precision": round(len(answer & gold) / len(answer), 3) if answer else (1.0 if not gold else 0.0),
        "recall": round(len(answer & gold) / len(gold), 3) if gold else 1.0,
    }


def run_oneshot(q):
    start = time.time()
    out, tokens, error, answer = {}, 0, None, set()
    try:
        out, tokens = chat_json(ONESHOT_SYSTEM, f"Question: {q['question']}")
        with duckdb.connect(str(POLY_DUCKDB_PATH), read_only=True) as con:
            pids = {str(r[0]) for r in con.execute(out["sql"]).fetchall()}
        coll = MongoClient(MONGO_URI)[POLY_MONGO_DB]["reviews"]
        docs = list(coll.find(out.get("mongo_filter") or {}, {"_id": 0, "product_id": 1, "review_id": 1}))
        answer = {(str(d["product_id"]), str(d["review_id"])) for d in docs if str(d["product_id"]) in pids}
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return {**score(answer, q["gold"]), "error": error, "tokens": tokens, "llm_calls": 1,
            "seconds": round(time.time() - start, 1), "query": out}


def run_incontext(q):
    start = time.time()
    products = [dict(zip(("product_id", "name", "color", "price"), p)) for p in PRODUCTS]
    data = "products:\n" + json.dumps(products) + "\n\nreviews:\n" + json.dumps(REVIEWS)
    out, tokens, error, answer = {}, 0, None, set()
    try:
        out, tokens = chat_json(INCONTEXT_SYSTEM, f"{data}\n\nQuestion: {q['question']}")
        answer = {(str(p), str(r)) for p, r in out.get("pairs", [])}
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return {**score(answer, q["gold"]), "error": error, "tokens": tokens, "llm_calls": 1,
            "seconds": round(time.time() - start, 1)}


def run_tree(tree, translators, gold):
    ex = SemExecutor(translators)
    start = time.time()
    try:
        rows, error = ex.run(tree), None
    except LeafFailed as e:
        rows, error = [], str(e)
    answer = {(str(r.get("product_id")), str(r.get("review_id"))) for r in rows}
    steps = [t for t in ex.trace if t["step"] in ("leaf", "compute", "check")]
    return {**score(answer, gold), "error": error, "seconds": round(time.time() - start, 1),
            "llm_calls": sum(t["llm_calls"] for t in steps), "tokens": sum(t["tokens"] for t in steps),
            "trace": ex.trace}


# ---------- driver ----------

METHODS = ["A-sem", "B-sem", "one-shot", "in-context"]


def evaluate(questions, repeats, methods):
    from polystore.translators import make_translators
    translators = make_translators() if any(m in SEM_TREES for m in methods) else None
    data = {"model": OPENAI_MODEL, "repeats": repeats, "questions": []}
    for q in questions:
        print(f"\n== {q['id']}: {q['question']}\n   gold {q['gold']}", flush=True)
        rec = {"id": q["id"], "question": q["question"], "semantic": q["semantic"], "gold": q["gold"], "methods": {}}
        data["questions"].append(rec)
        for m in methods:
            runs = rec["methods"][m] = []
            for i in range(repeats):
                if m in SEM_TREES:
                    run = run_tree(SEM_TREES[m](q), translators, q["gold"])
                elif m == "one-shot":
                    run = run_oneshot(q)
                else:
                    run = run_incontext(q)
                runs.append(run)
                OUT.write_text(json.dumps(data, indent=2, default=str))
                print(f"   {m:10} run {i + 1}: {'OK ' if run['correct'] else 'BAD'} P={run['precision']} "
                      f"R={run['recall']} {run['tokens']} tok {run['seconds']}s"
                      f"{'  ERR ' + run['error'][:100] if run['error'] else ''}", flush=True)
    return data


def summary(data):
    print(f"\nmodel {data['model']}, repeats {data['repeats']}")
    print(f"{'method':11} {'all':>7} {'text':>7} {'stars':>7} {'tokens':>7} {'sec':>5} {'P':>5} {'R':>5}")
    stats = {}
    for m in METHODS:
        rs = [(q, r) for q in data["questions"] for r in q["methods"].get(m, [])]
        if not rs:
            continue
        def acc(sel):
            sel = list(sel)
            return [sum(r["correct"] for _, r in sel), len(sel)]
        s = stats[m] = {
            "correct": acc(rs), "semantic": acc(x for x in rs if x[0]["semantic"]),
            "structured": acc(x for x in rs if not x[0]["semantic"]),
            "tokens": round(sum(r["tokens"] for _, r in rs) / len(rs)),
            "seconds": round(sum(r["seconds"] for _, r in rs) / len(rs), 1),
            "precision": round(sum(r["precision"] for _, r in rs) / len(rs), 2),
            "recall": round(sum(r["recall"] for _, r in rs) / len(rs), 2),
            "per_question": {q["id"]: "".join("o" if r["correct"] else "x" for r in q["methods"].get(m, []))
                             for q in data["questions"]},
        }
        f = lambda a: f"{a[0]}/{a[1]}"
        print(f"{m:11} {f(s['correct']):>7} {f(s['semantic']):>7} {f(s['structured']):>7} {s['tokens']:>7} "
              f"{s['seconds']:>5} {s['precision']:>5} {s['recall']:>5}")
    print("\nper question:")
    for q in data["questions"]:
        print(f"{q['id']:4} {'sem' if q['semantic'] else 'str'}  " +
              "  ".join(f"{m}:{stats[m]['per_question'][q['id']]}" for m in stats))
    (RESULTS_DIR / "final_eval_stats.json").write_text(json.dumps(stats, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(json.loads(OUT.read_text()))
        return
    require_openai_key()
    qs = [q for q in QUESTIONS if not args.only or q["id"] in args.only]
    summary(evaluate(qs, args.repeats, args.methods))


if __name__ == "__main__":
    main()
