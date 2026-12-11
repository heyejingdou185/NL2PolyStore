"""Centralized baseline: move both data sets into one relational engine and use only DIN-SQL.

This is the common alternative to querying two engines: copy (ETL) the MongoDB reviews into the
relational database, so one mature NL-to-SQL translator answers the whole question in one query.
  DuckDB data/centralized.duckdb
    products(product_id PK, name, color, price)
    reviews(review_id PK, product_id FK -> products, stars, text)
The full question goes to DIN-SQL (unmodified, same wrapper as the DuckDB leaf), the SQL runs on
this database, and the returned (product_id, review_id) pairs are scored against the same gold
answers as every other method (same 10 questions, gpt-4.1, temperature 0, 2 runs).

Needs no MongoDB server. Run from the project root (results -> results/centralized_eval.json):
  python -m polystore.centralized_baseline
  python -m polystore.centralized_baseline --only Q1 --repeats 1
  python -m polystore.centralized_baseline --summary
"""
import argparse
import json
import time
from pathlib import Path

import duckdb

from config import DATA_DIR, OPENAI_MODEL, RESULTS_DIR, require_openai_key
from polystore.init_polystore import PRODUCTS, REVIEWS
from polystore.questions import QUESTIONS

DB_PATH = DATA_DIR / "centralized.duckdb"
TABLES_JSON = Path(__file__).parent / "centralized_tables.json"
DB_ID = "centralized"
OUT = RESULTS_DIR / "centralized_eval.json"
SUFFIX = " Return the product_id and the review_id of each matching (product, review) pair."


def build_db():
    DATA_DIR.mkdir(exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("CREATE TABLE products (product_id VARCHAR PRIMARY KEY, name VARCHAR, color VARCHAR, price DOUBLE)")
        con.execute("CREATE TABLE reviews (review_id VARCHAR PRIMARY KEY, "
                    "product_id VARCHAR REFERENCES products(product_id), stars INTEGER, text VARCHAR)")
        con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
        con.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?)",
                        [(r["review_id"], r["product_id"], r["stars"], r["text"]) for r in REVIEWS])


def score(answer, gold):
    gold = {tuple(g) for g in gold}
    return {
        "answer": sorted(answer), "correct": answer == gold,
        "precision": round(len(answer & gold) / len(answer), 3) if answer else (1.0 if not gold else 0.0),
        "recall": round(len(answer & gold) / len(gold), 3) if gold else 1.0,
    }


def evaluate(questions, repeats):
    from path1_dinsql.din_sql import load_din_sql, use_schema
    from path1_dinsql.run_dinsql import LLM, din_sql
    from path1_dinsql.spider_schema import write_tables_json

    build_db()
    din = load_din_sql()
    write_tables_json(din, DB_PATH, TABLES_JSON, db_id=DB_ID)
    use_schema(din, TABLES_JSON)
    llm = LLM(OPENAI_MODEL)
    con = duckdb.connect(str(DB_PATH), read_only=True)

    data = {"model": OPENAI_MODEL, "repeats": repeats, "questions": []}
    for q in questions:
        print(f"\n== {q['id']}: {q['question']}\n   gold {q['gold']}", flush=True)
        rec = {"id": q["id"], "question": q["question"], "semantic": q["semantic"], "gold": q["gold"], "runs": []}
        data["questions"].append(rec)
        for i in range(repeats):
            calls, tokens, start = llm.calls, llm.tokens, time.time()
            sql, answer, error = None, set(), None
            try:
                sql = din_sql(din, llm, q["question"] + SUFFIX, DB_ID)["final_sql"]
                cursor = con.execute(sql)
                cols = [d[0].lower() for d in cursor.description]
                rows = [dict(zip(cols, r)) for r in cursor.fetchall()]
                if rows and not {"product_id", "review_id"} <= set(rows[0]):
                    raise ValueError(f"result lacks product_id/review_id columns: {cols}")
                answer = {(str(r["product_id"]), str(r["review_id"])) for r in rows}
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
            run = {**score(answer, q["gold"]), "error": error, "sql": sql,
                   "llm_calls": llm.calls - calls, "tokens": llm.tokens - tokens,
                   "seconds": round(time.time() - start, 1)}
            rec["runs"].append(run)
            OUT.write_text(json.dumps(data, indent=2, default=str))
            print(f"   run {i + 1}: {'OK ' if run['correct'] else 'BAD'} P={run['precision']} R={run['recall']} "
                  f"{run['tokens']} tok {run['seconds']}s\n   SQL: {sql}"
                  f"{'  ERR ' + error[:150] if error else ''}", flush=True)
    return data


def summary(data):
    rs = [(q, r) for q in data["questions"] for r in q["runs"]]

    def acc(sel):
        sel = list(sel)
        return [sum(r["correct"] for _, r in sel), len(sel)]

    s = {
        "correct": acc(rs), "semantic": acc(x for x in rs if x[0]["semantic"]),
        "structured": acc(x for x in rs if not x[0]["semantic"]),
        "tokens": round(sum(r["tokens"] for _, r in rs) / len(rs)),
        "llm_calls": round(sum(r["llm_calls"] for _, r in rs) / len(rs), 1),
        "seconds": round(sum(r["seconds"] for _, r in rs) / len(rs), 1),
        "precision": round(sum(r["precision"] for _, r in rs) / len(rs), 2),
        "recall": round(sum(r["recall"] for _, r in rs) / len(rs), 2),
        "keyword_filters": sum(bool(r["sql"]) and " like " in r["sql"].lower() for q, r in rs if q["semantic"]),
        "semantic_runs": sum(1 for q, _ in rs if q["semantic"]),
        "per_question": {q["id"]: "".join("o" if r["correct"] else "x" for r in q["runs"]) for q in data["questions"]},
    }
    f = lambda a: f"{a[0]}/{a[1]}"
    print(f"\ncentralized (DIN-SQL only): all {f(s['correct'])}  text {f(s['semantic'])}  stars {f(s['structured'])}  "
          f"{s['tokens']} tok  {s['llm_calls']} calls  {s['seconds']}s  P={s['precision']} R={s['recall']}")
    print(f"text-question SQL using LIKE: {s['keyword_filters']} of {s['semantic_runs']}")
    print("per question:", s["per_question"])
    (RESULTS_DIR / "centralized_eval_stats.json").write_text(json.dumps(s, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(json.loads(OUT.read_text()))
        return
    require_openai_key()
    qs = [q for q in QUESTIONS if not args.only or q["id"] in args.only]
    summary(evaluate(qs, args.repeats))


if __name__ == "__main__":
    main()
