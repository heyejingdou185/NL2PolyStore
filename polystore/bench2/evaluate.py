"""Evaluate the main methods on benchmark 2 (restaurants), with the same settings as benchmark 1.

Methods (same definitions as in evaluate.py / final_eval.py / centralized_baseline.py):
  hand-A       bind join MongoDB -> DuckDB, keyword-style leaves (the translators as they are)
  A-sem        tree A with the semantic Check after an "every review" MongoDB leaf
  B-sem        independent leaves with the same Check
  one-shot     one LLM call writes one SQL query and one MongoDB filter; joined on restaurant_id
  centralized  reviews copied into DuckDB; the whole question goes to DIN-SQL only
Same model (gpt-4.1, temperature 0), 2 runs, exact-match scoring of (restaurant_id, review_id) pairs.

Needs MongoDB (MONGO_URI, default localhost:27017). Run from the project root:
  python -m polystore.bench2.data                 # load the data
  python -m polystore.bench2.evaluate             # -> results/bench2_eval.json
  python -m polystore.bench2.evaluate --only Q1 --repeats 1 --methods A-sem
  python -m polystore.bench2.evaluate --summary   # -> results/bench2_eval_stats.json
"""
import argparse
import json
import time
from pathlib import Path

import duckdb
from pymongo import MongoClient

from config import DATA_DIR, MONGO_URI, OPENAI_MODEL, RESULTS_DIR, require_openai_key
from polystore.bench2.data import DUCKDB_PATH, KEY, MONGO_DB, RESTAURANTS, RESTAURANTS_DDL, REVIEWS
from polystore.bench2.questions import QUESTIONS
from polystore.tree import Binding, Combine, Leaf, LeafFailed

OUT = RESULTS_DIR / "bench2_eval.json"
HERE = Path(__file__).parent
METHODS = ["hand-A", "A-sem", "B-sem", "one-shot", "centralized"]

RET_T = "Return restaurant_id, name, cuisine, neighborhood and price."
RET_R = "Return review_id, restaurant_id, stars and text for each."


def score(answer, gold):
    gold = {tuple(g) for g in gold}
    return {
        "answer": sorted(answer), "correct": answer == gold,
        "precision": round(len(answer & gold) / len(answer), 3) if answer else (1.0 if not gold else 0.0),
        "recall": round(len(answer & gold) / len(gold), 3) if gold else 1.0,
    }


# ---------- trees ----------

def trees(Check):
    def hand_a(q):
        reviews = Leaf("mongodb", f"Find the reviews that {q['doc_cond']}. {RET_R}")
        rest = Leaf("duckdb", f"Which restaurants with restaurant_id in ({{values}}) {q['sql_cond']}? {RET_T}")
        return Combine(KEY, reviews, Binding(KEY, reviews, rest))

    def a_sem(q):
        reviews = Check(q["doc_cond"], Leaf("mongodb", f"List every review. {RET_R}"))
        rest = Leaf("duckdb", f"Which restaurants with restaurant_id in ({{values}}) {q['sql_cond']}? {RET_T}")
        return Combine(KEY, reviews, Binding(KEY, reviews, rest))

    def b_sem(q):
        reviews = Check(q["doc_cond"], Leaf("mongodb", f"List every review. {RET_R}"))
        rest = Leaf("duckdb", f"Which restaurants {q['sql_cond']}? {RET_T}")
        return Combine(KEY, reviews, rest)

    return {"hand-A": hand_a, "A-sem": a_sem, "B-sem": b_sem}


def make_translators():
    from path1_dinsql.din_sql import load_din_sql, use_schema
    from path1_dinsql.spider_schema import write_tables_json
    from polystore.translators import MQLTranslator, MQL_TOP_K, SQLTranslator
    from path1_dinsql.run_dinsql import LLM
    from path2_text2mql.run_text2mql import build_agent

    sql = SQLTranslator.__new__(SQLTranslator)  # same class, our database
    sql.din = load_din_sql()
    tables_json = HERE / "tables.json"
    write_tables_json(sql.din, DUCKDB_PATH, tables_json, db_id="bench2")
    use_schema(sql.din, tables_json)
    sql.llm = LLM(OPENAI_MODEL)
    sql.con = duckdb.connect(str(DUCKDB_PATH), read_only=True)

    mql = MQLTranslator.__new__(MQLTranslator)
    mql.agent = build_agent(OPENAI_MODEL, database=MONGO_DB, top_k=MQL_TOP_K)
    return {"duckdb": BoundSQL(sql), "mongodb": mql}


class BoundSQL:
    """SQLTranslator.__call__ passes DB_ID "polystore" to DIN-SQL; this wrapper uses "bench2"."""

    def __init__(self, sql):
        self.sql = sql

    def __call__(self, nl):
        from path1_dinsql.run_dinsql import din_sql
        s = self.sql
        calls, tokens = s.llm.calls, s.llm.tokens
        query = din_sql(s.din, s.llm, nl, "bench2")["final_sql"]
        out = {"query": query, "rows": [], "error": None}
        try:
            cur = s.con.execute(query)
            cols = [d[0] for d in cur.description]
            out["rows"] = [dict(zip(cols, row)) for row in cur.fetchall()]
        except Exception as e:
            out["error"] = f"SQL failed: {e}"
        out["llm_calls"] = s.llm.calls - calls
        out["tokens"] = s.llm.tokens - tokens
        return out


def run_tree(tree, translators, gold):
    from polystore.final_eval import SemExecutor
    ex = SemExecutor(translators)
    start = time.time()
    try:
        rows, error = ex.run(tree), None
    except LeafFailed as e:
        rows, error = [], str(e)
    answer = {(str(r.get(KEY)), str(r.get("review_id"))) for r in rows}
    steps = [t for t in ex.trace if t["step"] in ("leaf", "compute", "check")]
    return {**score(answer, gold), "error": error, "seconds": round(time.time() - start, 1),
            "llm_calls": sum(t["llm_calls"] for t in steps), "tokens": sum(t["tokens"] for t in steps),
            "trace": ex.trace}


# ---------- baselines ----------

SCHEMAS = """- DuckDB (SQL): table restaurants(restaurant_id VARCHAR PRIMARY KEY, name VARCHAR, cuisine VARCHAR,
  neighborhood VARCHAR, price DOUBLE)   -- price = average price per person in dollars
- MongoDB: collection reviews {review_id: string, restaurant_id: string, stars: int 1-5, text: string}
  reviews.restaurant_id references restaurants.restaurant_id. The two databases cannot query each other."""

ONESHOT_SYSTEM = f"""You answer questions over two databases:
{SCHEMAS}
Write one DuckDB SQL query over restaurants and one MongoDB find filter over reviews. We run both and
join the results on restaurant_id. The answer is every (restaurant_id, review_id) pair that matches.
Answer as JSON: {{"sql": "SELECT restaurant_id ... FROM restaurants ...", "mongo_filter": {{...}}}}"""


def run_oneshot(q):
    from polystore.final_eval import chat_json
    start = time.time()
    out, tokens, error, answer = {}, 0, None, set()
    try:
        out, tokens = chat_json(ONESHOT_SYSTEM, f"Question: {q['question']}")
        with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
            ids = {str(r[0]) for r in con.execute(out["sql"]).fetchall()}
        coll = MongoClient(MONGO_URI)[MONGO_DB]["reviews"]
        docs = list(coll.find(out.get("mongo_filter") or {}, {"_id": 0, KEY: 1, "review_id": 1}))
        answer = {(str(d[KEY]), str(d["review_id"])) for d in docs if str(d[KEY]) in ids}
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return {**score(answer, q["gold"]), "error": error, "tokens": tokens, "llm_calls": 1,
            "seconds": round(time.time() - start, 1), "query": out}


CENTRAL_DB = DATA_DIR / "bench2_centralized.duckdb"
SUFFIX = " Return the restaurant_id and the review_id of each matching (restaurant, review) pair."


class Centralized:
    def __init__(self):
        from path1_dinsql.din_sql import load_din_sql, use_schema
        from path1_dinsql.run_dinsql import LLM
        from path1_dinsql.spider_schema import write_tables_json
        CENTRAL_DB.unlink(missing_ok=True)
        with duckdb.connect(str(CENTRAL_DB)) as con:
            con.execute(RESTAURANTS_DDL)
            con.execute("CREATE TABLE reviews (review_id VARCHAR PRIMARY KEY, restaurant_id VARCHAR "
                        "REFERENCES restaurants(restaurant_id), stars INTEGER, text VARCHAR)")
            con.executemany("INSERT INTO restaurants VALUES (?, ?, ?, ?, ?)", RESTAURANTS)
            con.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?)",
                            [(r["review_id"], r[KEY], r["stars"], r["text"]) for r in REVIEWS])
        self.din = load_din_sql()
        tables_json = HERE / "centralized_tables.json"
        write_tables_json(self.din, CENTRAL_DB, tables_json, db_id="bench2c")
        use_schema(self.din, tables_json)
        self.llm = LLM(OPENAI_MODEL)
        self.con = duckdb.connect(str(CENTRAL_DB), read_only=True)

    def __call__(self, q):
        from path1_dinsql.run_dinsql import din_sql
        calls, tokens, start = self.llm.calls, self.llm.tokens, time.time()
        sql, answer, error = None, set(), None
        try:
            sql = din_sql(self.din, self.llm, q["question"] + SUFFIX, "bench2c")["final_sql"]
            cur = self.con.execute(sql)
            cols = [d[0].lower() for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            if rows and not {KEY, "review_id"} <= set(rows[0]):
                raise ValueError(f"result lacks {KEY}/review_id columns: {cols}")
            answer = {(str(r[KEY]), str(r["review_id"])) for r in rows}
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        return {**score(answer, q["gold"]), "error": error, "query": sql, "llm_calls": self.llm.calls - calls,
                "tokens": self.llm.tokens - tokens, "seconds": round(time.time() - start, 1)}


# ---------- driver ----------

def evaluate(questions, repeats, methods):
    from polystore.final_eval import Check
    tree_makers = trees(Check)
    translators = make_translators() if any(m in tree_makers for m in methods) else None
    central = Centralized() if "centralized" in methods else None
    data = json.loads(OUT.read_text()) if OUT.exists() else {"model": OPENAI_MODEL, "repeats": repeats, "questions": []}
    by_id = {q["id"]: q for q in data["questions"]}
    for q in questions:
        print(f"\n== {q['id']}: {q['question']}\n   gold {q['gold']}", flush=True)
        rec = by_id.get(q["id"])
        if rec is None:
            rec = by_id[q["id"]] = {"id": q["id"], "question": q["question"], "semantic": q["semantic"],
                                    "gold": q["gold"], "methods": {}}
            data["questions"].append(rec)
        for m in methods:
            runs = rec["methods"][m] = []
            for i in range(repeats):
                if m in tree_makers:
                    run = run_tree(tree_makers[m](q), translators, q["gold"])
                elif m == "one-shot":
                    run = run_oneshot(q)
                else:
                    run = central(q)
                runs.append(run)
                OUT.write_text(json.dumps(data, indent=2, default=str))
                print(f"   {m:11} run {i + 1}: {'OK ' if run['correct'] else 'BAD'} P={run['precision']} "
                      f"R={run['recall']} {run['tokens']} tok {run['seconds']}s"
                      f"{'  ERR ' + run['error'][:120] if run['error'] else ''}", flush=True)
    data["questions"].sort(key=lambda r: int(r["id"][1:]))
    OUT.write_text(json.dumps(data, indent=2, default=str))
    return data


def summary(data):
    print(f"\nbenchmark 2, model {data['model']}")
    print(f"{'method':12} {'all':>7} {'text':>7} {'stars':>7} {'tokens':>7} {'sec':>5} {'P':>5} {'R':>5}")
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
        print(f"{m:12} {f(s['correct']):>7} {f(s['semantic']):>7} {f(s['structured']):>7} {s['tokens']:>7} "
              f"{s['seconds']:>5} {s['precision']:>5} {s['recall']:>5}")
    print("\nper question:")
    for q in data["questions"]:
        print(f"{q['id']:4} {'sem' if q['semantic'] else 'str'}  " +
              "  ".join(f"{m}:{stats[m]['per_question'][q['id']]}" for m in stats))
    (RESULTS_DIR / "bench2_eval_stats.json").write_text(json.dumps(stats, indent=2))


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
